"""Claude API research engine with built-in web search and strict anti-fabrication rules.

Uses Anthropic's Messages API with the official `web_search_20250305` tool to:
1. Autonomously discover real companies matching a category and location.
2. Combine web-search evidence with BeautifulSoup website scrapes to extract
   structured business contact fields and field-level verification statuses.
3. Track token/search usage and enforce strict request and USD budget limits.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import anthropic

from axit_research.config import (
    NOT_FOUND,
    PARTIALLY_VERIFIED,
    STATUS_NOT_FOUND,
    VALID_VERIFICATION_STATUSES,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
    ResearchConfig,
    get_anthropic_api_key,
)
from axit_research.models import CompanyCandidate, CompanyRecord, utc_today_str
from axit_research.scraper import WebsiteResearchResult

_EMPTY_SYNONYMS = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "not available",
    "not found",
    "unknown",
    "unavailable",
    "-",
}


class BudgetExceededError(RuntimeError):
    """Raised when a job hits its configured API call, search, or USD cost cap."""


@dataclass
class ApiUsageDelta:
    """Resource usage consumed by a single Claude API call."""

    api_calls: int = 1
    web_searches: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cited_urls: list[str] = field(default_factory=list)


@dataclass
class BudgetState:
    """Cumulative API consumption for a job used to enforce cost controls."""

    api_calls_used: int = 0
    web_searches_used: int = 0
    input_tokens_used: int = 0
    output_tokens_used: int = 0
    estimated_cost_usd: float = 0.0

    def check_limits(self, config: ResearchConfig) -> None:
        if self.api_calls_used >= config.max_api_calls_per_job:
            raise BudgetExceededError(
                f"API call limit reached ({self.api_calls_used}/{config.max_api_calls_per_job})."
            )
        if self.web_searches_used >= config.max_web_searches_per_job:
            raise BudgetExceededError(
                f"Web search limit reached ({self.web_searches_used}/{config.max_web_searches_per_job})."
            )
        if self.estimated_cost_usd >= config.max_cost_usd_per_job:
            raise BudgetExceededError(
                f"Estimated USD budget reached (${self.estimated_cost_usd:.3f}/${config.max_cost_usd_per_job:.2f})."
            )

    def remaining_web_searches(self, config: ResearchConfig) -> int:
        return max(0, config.max_web_searches_per_job - self.web_searches_used)

    def record(self, delta: ApiUsageDelta) -> None:
        self.api_calls_used += delta.api_calls
        self.web_searches_used += delta.web_searches
        self.input_tokens_used += delta.input_tokens
        self.output_tokens_used += delta.output_tokens
        self.estimated_cost_usd = round(
            self.estimated_cost_usd + delta.estimated_cost_usd, 6
        )


def _extract_json_from_text(raw_text: str) -> Any:
    """Extract the first valid JSON object or array from Claude's text response."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty response from Claude API.")

    # Check fenced ```json ... ``` blocks first
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in fenced:
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    # Direct parse attempt
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...} or [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not parse JSON from Claude output: {text[:240]}")


def _normalize_field_value(value: Any) -> str:
    """Normalize missing or placeholder strings to exact 'Not Found'."""
    if value is None:
        return NOT_FOUND
    if isinstance(value, list):
        cleaned = [str(v).strip() for v in value if str(v).strip()]
        value = "; ".join(cleaned)
    text = str(value).strip()
    if text.lower() in _EMPTY_SYNONYMS:
        return NOT_FOUND
    return text


def _normalize_status(value: str, raw_status: Any) -> str:
    """Ensure verification status is valid and matches whether a value exists."""
    if value == NOT_FOUND:
        return STATUS_NOT_FOUND
    status = str(raw_status or "").strip()
    if status in VALID_VERIFICATION_STATUSES and status != STATUS_NOT_FOUND:
        return status
    return PARTIALLY_VERIFIED


class ClaudeResearchEngine:
    """Wrapper around Anthropic Messages API + web search for grounded business research."""

    def __init__(
        self,
        config: ResearchConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or ResearchConfig()
        if client is not None:
            self.client = client
        else:
            api_key = get_anthropic_api_key()
            if not api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Set it in your environment "
                    "or local .env file before running live research."
                )
            self.client = anthropic.Anthropic(api_key=api_key)

    # ------------------------------------------------------------------
    # Response inspection helpers
    # ------------------------------------------------------------------

    def _parse_response_metadata(self, response: Any) -> tuple[str, ApiUsageDelta]:
        """Extract assistant text, token/search usage, and real cited web URLs."""
        text_parts: list[str] = []
        cited_urls: list[str] = []
        web_search_blocks = 0

        content_blocks = getattr(response, "content", None) or []
        for block in content_blocks:
            btype = getattr(block, "type", None) or (
                block.get("type") if isinstance(block, dict) else None
            )
            if btype == "text":
                text = getattr(block, "text", None) or (
                    block.get("text", "") if isinstance(block, dict) else ""
                )
                if text:
                    text_parts.append(str(text))
                citations = getattr(block, "citations", None) or (
                    block.get("citations") if isinstance(block, dict) else None
                )
                if citations:
                    for cite in citations:
                        url = getattr(cite, "url", None) or (
                            cite.get("url") if isinstance(cite, dict) else None
                        )
                        if url and str(url).startswith(("http://", "https://")):
                            cited_urls.append(str(url))
            elif btype == "web_search_tool_result":
                web_search_blocks += 1
                results = getattr(block, "content", None) or (
                    block.get("content") if isinstance(block, dict) else None
                )
                if isinstance(results, list):
                    for item in results:
                        url = getattr(item, "url", None) or (
                            item.get("url") if isinstance(item, dict) else None
                        )
                        if url and str(url).startswith(("http://", "https://")):
                            cited_urls.append(str(url))

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

        # Official Anthropic server_tool_use counter if present, else block count
        server_tool_use = getattr(usage, "server_tool_use", None)
        api_web_searches = int(
            getattr(server_tool_use, "web_search_requests", 0) or 0
        )
        web_searches = max(api_web_searches, web_search_blocks)

        cost = self.config.estimate_cost_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            web_searches=web_searches,
        )

        # Deduplicate cited URLs in order
        unique_urls: list[str] = []
        seen: set[str] = set()
        for url in cited_urls:
            if url not in seen:
                seen.add(url)
                unique_urls.append(url)

        delta = ApiUsageDelta(
            api_calls=1,
            web_searches=web_searches,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=cost,
            cited_urls=unique_urls,
        )
        return "\n".join(text_parts).strip(), delta

    # ------------------------------------------------------------------
    # Stage 1: Autonomous Company Discovery
    # ------------------------------------------------------------------

    def discover_companies(
        self,
        category: str,
        location: str,
        count: int,
        budget: BudgetState,
        *,
        exclude_names: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> tuple[list[CompanyCandidate], ApiUsageDelta]:
        """Discover real businesses in the requested category and location."""
        budget.check_limits(self.config)
        remaining_searches = budget.remaining_web_searches(self.config)
        if remaining_searches <= 0:
            raise BudgetExceededError("No web search budget left for discovery.")

        max_uses = min(max(3, count), remaining_searches, 8)
        exclude_note = ""
        if exclude_names or exclude_domains:
            names_str = ", ".join((exclude_names or [])[:30])
            domains_str = ", ".join((exclude_domains or [])[:30])
            exclude_note = (
                f"\nDo NOT include any of these already-known companies: "
                f"names=[{names_str}], domains=[{domains_str}]."
            )

        system_prompt = (
            "You are Axit Research AI V1, a strict, fact-checked business research assistant.\n"
            "STRICT RULES:\n"
            "1. Use web search to find REAL, currently operating companies matching the user's industry and location.\n"
            "2. NEVER invent, fabricate, or guess any company name or website URL.\n"
            "3. Prefer companies that have an official public website.\n"
            "4. Skip directories, aggregators, and blog listicles as the company itself — return actual businesses.\n"
            "5. Output ONLY valid JSON matching the exact requested schema."
        )

        user_prompt = (
            f"Find {count} real companies in the '{category}' industry located in '{location}'.\n"
            f"If fewer than {count} verified real companies can be confirmed, return only the verified ones."
            f"{exclude_note}\n\n"
            "Return ONLY a JSON object with this exact structure:\n"
            "{\n"
            '  "companies": [\n'
            "    {\n"
            '      "company_name": "Official company name",\n'
            '      "website": "https://official-website.com or Not Found",\n'
            '      "source_url": "https://url-where-found.com",\n'
            '      "discovery_notes": "Short 1-sentence reason this matches category and location"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        response = self.client.messages.create(
            model=self.config.claude_model,
            max_tokens=2048,
            temperature=0,
            system=system_prompt,
            tools=[
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": max_uses,
                }
            ],
            messages=[{"role": "user", "content": user_prompt}],
        )

        raw_text, delta = self._parse_response_metadata(response)
        budget.record(delta)

        parsed = _extract_json_from_text(raw_text)
        raw_list = (
            parsed.get("companies", [])
            if isinstance(parsed, dict)
            else parsed
            if isinstance(parsed, list)
            else []
        )

        candidates: list[CompanyCandidate] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            name = _normalize_field_value(item.get("company_name"))
            if name == NOT_FOUND:
                continue
            website = _normalize_field_value(item.get("website"))
            source_url = _normalize_field_value(item.get("source_url"))
            if source_url == NOT_FOUND and website != NOT_FOUND:
                source_url = website
            notes = str(item.get("discovery_notes", "")).strip()
            candidates.append(
                CompanyCandidate(
                    company_name=name,
                    website=website,
                    source_url=source_url,
                    discovery_notes=notes,
                )
            )

        return candidates[:count], delta

    # ------------------------------------------------------------------
    # Stage 2: Deep Public Website + Web Search Extraction & Verification
    # ------------------------------------------------------------------

    def extract_and_verify_company(
        self,
        candidate: CompanyCandidate,
        category: str,
        location: str,
        website_result: WebsiteResearchResult,
        budget: BudgetState,
    ) -> tuple[CompanyRecord, ApiUsageDelta]:
        """Synthesize verified company details from scraped public pages + optional web search."""
        budget.check_limits(self.config)

        # Decide whether we still need a small capped web search for missing fields
        missing_key_fields = (
            not website_result.succeeded
            or not website_result.emails
            or not website_result.phones
            or not website_result.linkedin_urls
            or not website_result.addresses
        )
        remaining_searches = budget.remaining_web_searches(self.config)
        tools: list[dict[str, Any]] = []
        if missing_key_fields and remaining_searches > 0:
            tools.append(
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": min(2, remaining_searches),
                }
            )

        system_prompt = (
            "You are Axit Research AI V1, a strictly factual business research analyst.\n"
            "STRICT ANTI-FABRICATION RULES:\n"
            "1. NEVER fabricate, guess, or infer any email (e.g. do NOT guess info@domain.com), phone, address, or LinkedIn URL.\n"
            "2. Use ONLY publicly available business contact information observed in the scraped website data or verified web search results.\n"
            "3. If a field is not explicitly present in the evidence, set its value to exact string \"Not Found\" and its status to \"Not Found\".\n"
            "4. For LinkedIn, include ONLY an official company page URL (linkedin.com/company/...), never personal employee profiles.\n"
            "5. Never generate outreach messages or sales copy.\n"
            "6. Allowed verification status values are EXACTLY one of:\n"
            f'   - "{VERIFIED_WEBSITE}" (directly visible on the company website data provided)\n'
            f'   - "{VERIFIED_WEB_SEARCH}" (confirmed via a cited public web search result)\n'
            f'   - "{PARTIALLY_VERIFIED}" (found in a secondary public source without full confirmation)\n'
            f'   - "{STATUS_NOT_FOUND}" (when value is "Not Found")\n'
            "7. Output ONLY valid JSON matching the exact schema."
        )

        website_summary = {
            "base_url": website_result.base_url,
            "pages_visited": website_result.pages_visited,
            "blocked_urls": website_result.blocked_urls,
            "errors": website_result.errors,
            "emails_found_on_site": website_result.emails[:10],
            "phones_found_on_site": website_result.phones[:10],
            "linkedin_urls_found_on_site": website_result.linkedin_urls[:5],
            "addresses_found_on_site": website_result.addresses[:5],
        }

        user_prompt = (
            f"Research and verify public business contact information for this real company:\n"
            f"- Target Category: {category}\n"
            f"- Target Location: {location}\n"
            f"- Discovered Company Name: {candidate.company_name}\n"
            f"- Discovered Website: {candidate.website}\n"
            f"- Discovery Source URL: {candidate.source_url}\n"
            f"- Discovery Notes: {candidate.discovery_notes}\n\n"
            f"PUBLIC WEBSITE SCRAPE SUMMARY (BeautifulSoup):\n"
            f"{json.dumps(website_summary, indent=2)}\n\n"
            f"PUBLIC WEBSITE VISIBLE TEXT EXCERPT:\n"
            f"{website_result.combined_text or '(Website could not be scraped or was restricted)'}\n\n"
            "If important fields (official website, email, phone, address, LinkedIn company URL, or services) "
            "are missing from the website scrape and web_search is available, perform targeted web searches "
            "for this exact company. Otherwise rely strictly on the website scrape.\n\n"
            "Return ONLY a JSON object with this exact schema:\n"
            "{\n"
            '  "company_name": "...",\n'
            '  "company_name_status": "Verified (Website) | Verified (Web Search) | Partially Verified | Not Found",\n'
            '  "business_email": "... or Not Found",\n'
            '  "business_email_status": "...",\n'
            '  "business_phone": "... or Not Found",\n'
            '  "business_phone_status": "...",\n'
            '  "website": "... or Not Found",\n'
            '  "website_status": "...",\n'
            '  "address": "... or Not Found",\n'
            '  "address_status": "...",\n'
            '  "linkedin_url": "... or Not Found",\n'
            '  "linkedin_url_status": "...",\n'
            '  "business_services": "Concise factual summary of services or Not Found",\n'
            '  "business_services_status": "...",\n'
            '  "source_urls": ["https://..."],\n'
            '  "evidence_notes": "Brief factual note citing where fields came from or noting website restrictions"\n'
            "}"
        )

        request_kwargs: dict[str, Any] = {
            "model": self.config.claude_model,
            "max_tokens": 1800,
            "temperature": 0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if tools:
            request_kwargs["tools"] = tools

        response = self.client.messages.create(**request_kwargs)
        raw_text, delta = self._parse_response_metadata(response)
        budget.record(delta)

        parsed = _extract_json_from_text(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object for company extraction.")

        record = self._apply_verification_guardrails(
            parsed=parsed,
            candidate=candidate,
            website_result=website_result,
            cited_urls=delta.cited_urls,
        )
        return record, delta

    # ------------------------------------------------------------------
    # Programmatic Anti-Fabrication & Cross-Verification Guardrails
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_verification_guardrails(
        *,
        parsed: dict[str, Any],
        candidate: CompanyCandidate,
        website_result: WebsiteResearchResult,
        cited_urls: list[str],
    ) -> CompanyRecord:
        """Cross-check Claude's JSON against actual scraped evidence and citations."""
        site_scraped = website_result.succeeded
        has_search_citations = len(cited_urls) > 0

        company_name = _normalize_field_value(parsed.get("company_name"))
        if company_name == NOT_FOUND:
            company_name = candidate.company_name

        website = _normalize_field_value(parsed.get("website"))
        if website == NOT_FOUND and candidate.website != NOT_FOUND:
            website = candidate.website

        email = _normalize_field_value(parsed.get("business_email"))
        phone = _normalize_field_value(parsed.get("business_phone"))
        address = _normalize_field_value(parsed.get("address"))
        linkedin = _normalize_field_value(parsed.get("linkedin_url"))
        services = _normalize_field_value(parsed.get("business_services"))

        # Reject non-company LinkedIn URLs (e.g. personal /in/ profiles)
        if linkedin != NOT_FOUND and "linkedin.com/company/" not in linkedin.lower():
            linkedin = NOT_FOUND

        # Backfill directly observed website facts if Claude missed them
        if email == NOT_FOUND and website_result.emails:
            email = website_result.emails[0]
        if phone == NOT_FOUND and website_result.phones:
            phone = website_result.phones[0]
        if linkedin == NOT_FOUND and website_result.linkedin_urls:
            linkedin = website_result.linkedin_urls[0]
        if address == NOT_FOUND and website_result.addresses:
            address = website_result.addresses[0]

        def resolve_status(
            value: str,
            raw_status: Any,
            *,
            observed_on_site: bool = False,
        ) -> str:
            if value == NOT_FOUND:
                return STATUS_NOT_FOUND
            if observed_on_site:
                return VERIFIED_WEBSITE
            status = _normalize_status(value, raw_status)
            # Prevent claiming "Verified (Website)" if website was never scraped
            if status == VERIFIED_WEBSITE and not site_scraped:
                return VERIFIED_WEB_SEARCH if has_search_citations else PARTIALLY_VERIFIED
            if status == VERIFIED_WEB_SEARCH and not has_search_citations and not candidate.source_url.startswith("http"):
                return PARTIALLY_VERIFIED
            return status

        site_text_lower = website_result.combined_text.lower()
        email_on_site = (
            email != NOT_FOUND
            and (
                email.lower() in {e.lower() for e in website_result.emails}
                or email.lower() in site_text_lower
            )
        )
        phone_digits = re.sub(r"\D", "", phone)
        phone_on_site = (
            phone != NOT_FOUND
            and bool(phone_digits)
            and any(
                re.sub(r"\D", "", p) == phone_digits for p in website_result.phones
            )
        )
        linkedin_on_site = (
            linkedin != NOT_FOUND
            and linkedin.rstrip("/").lower()
            in {u.rstrip("/").lower() for u in website_result.linkedin_urls}
        )
        address_on_site = (
            address != NOT_FOUND
            and any(
                address.lower() in a.lower() or a.lower() in address.lower()
                for a in website_result.addresses
            )
        )

        # Gather all real evidence URLs
        raw_sources = parsed.get("source_urls")
        model_sources = (
            [str(u) for u in raw_sources if isinstance(u, str)]
            if isinstance(raw_sources, list)
            else []
        )
        all_sources: list[str] = []
        all_sources.extend(website_result.pages_visited)
        if candidate.source_url.startswith(("http://", "https://")):
            all_sources.append(candidate.source_url)
        all_sources.extend(cited_urls)
        all_sources.extend(model_sources)

        evidence_notes = str(parsed.get("evidence_notes", "")).strip()
        if website_result.blocked_urls:
            restriction_note = (
                f"Website access restricted on: {', '.join(website_result.blocked_urls)}"
            )
            evidence_notes = (
                f"{evidence_notes} | {restriction_note}".strip(" |")
                if evidence_notes
                else restriction_note
            )

        return CompanyRecord(
            company_name=company_name,
            business_email=email,
            business_phone=phone,
            website=website,
            address=address,
            linkedin_url=linkedin,
            business_services=services,
            source_urls=all_sources,
            company_name_status=resolve_status(
                company_name,
                parsed.get("company_name_status"),
                observed_on_site=site_scraped and company_name.lower() in site_text_lower,
            ),
            business_email_status=resolve_status(
                email,
                parsed.get("business_email_status"),
                observed_on_site=email_on_site,
            ),
            business_phone_status=resolve_status(
                phone,
                parsed.get("business_phone_status"),
                observed_on_site=phone_on_site,
            ),
            website_status=resolve_status(
                website,
                parsed.get("website_status"),
                observed_on_site=site_scraped,
            ),
            address_status=resolve_status(
                address,
                parsed.get("address_status"),
                observed_on_site=address_on_site,
            ),
            linkedin_url_status=resolve_status(
                linkedin,
                parsed.get("linkedin_url_status"),
                observed_on_site=linkedin_on_site,
            ),
            business_services_status=resolve_status(
                services,
                parsed.get("business_services_status"),
                observed_on_site=site_scraped and services != NOT_FOUND,
            ),
            evidence_notes=evidence_notes,
            research_date=utc_today_str(),
        )
