"""Free-tier friendly research engine powered by Gemini API + DuckDuckGo web search.

Supports:
- Standard Google AI Studio Free Tier keys (`AIza...`) via `GEMINI_API_KEY`
- Google Cloud Vertex AI Express Mode keys (`AQ....`) automatically
- Free public web search via DuckDuckGo (`ddgs`) with zero per-search charges
- Identical strict anti-fabrication and verification guardrails as the Claude engine
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from ddgs import DDGS
from google import genai
from google.genai import types as genai_types

from axit_research.claude_researcher import (
    ApiUsageDelta,
    BudgetExceededError,
    BudgetState,
    ClaudeResearchEngine,
    _extract_json_from_text,
    _normalize_field_value,
)
from axit_research.config import (
    NOT_FOUND,
    PARTIALLY_VERIFIED,
    STATUS_NOT_FOUND,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
    ResearchConfig,
    get_gemini_api_key,
    should_use_vertex_express,
)
from axit_research.models import CompanyCandidate, CompanyRecord
from axit_research.scraper import WebsiteResearchResult


def default_duckduckgo_search(query: str, max_results: int = 8) -> list[dict[str, str]]:
    """Run a free public web search using DuckDuckGo and return title/href/body items."""
    results: list[dict[str, str]] = []
    with DDGS() as ddgs:
        raw_items = ddgs.text(query, max_results=max_results) or []
        for item in raw_items:
            href = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            body = str(item.get("body") or item.get("snippet") or "").strip()
            if href.startswith(("http://", "https://")):
                results.append({"title": title, "url": href, "snippet": body})
    return results


class GeminiFreeResearchEngine:
    """Gemini + free DuckDuckGo search engine with strict verification guardrails."""

    def __init__(
        self,
        config: ResearchConfig | None = None,
        client: Any | None = None,
        search_fn: Callable[[str, int], list[dict[str, str]]] = default_duckduckgo_search,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or ResearchConfig()
        self._search_fn = search_fn
        self._sleep = sleep_fn
        self.using_vertex_express = False

        if client is not None:
            self.client = client
        else:
            api_key = get_gemini_api_key()
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Get a free key at "
                    "https://aistudio.google.com/app/api-keys and set GEMINI_API_KEY "
                    "in your environment or local .env file."
                )
            if should_use_vertex_express(api_key):
                self.using_vertex_express = True
                self.client = genai.Client(vertexai=True, api_key=api_key)
            else:
                self.client = genai.Client(api_key=api_key)

    def _call_gemini(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        web_searches_done: int,
        cited_urls: list[str],
    ) -> tuple[str, ApiUsageDelta]:
        """Execute a single Gemini generate_content call and record usage."""
        response = self.client.models.generate_content(
            model=self.config.gemini_model,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        raw_text = str(getattr(response, "text", "") or "").strip()
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

        unique_urls: list[str] = []
        seen: set[str] = set()
        for url in cited_urls:
            if url.startswith(("http://", "https://")) and url not in seen:
                seen.add(url)
                unique_urls.append(url)

        delta = ApiUsageDelta(
            api_calls=1,
            web_searches=web_searches_done,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=self.config.estimate_cost_usd(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                web_searches=web_searches_done,
                provider="gemini",
            ),
            cited_urls=unique_urls,
        )
        return raw_text, delta

    # ------------------------------------------------------------------
    # Stage 1: Autonomous Company Discovery (Free DuckDuckGo + Gemini)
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
        """Search the public web via DuckDuckGo and use Gemini to pick real businesses."""
        budget.check_limits(self.config)
        remaining_searches = budget.remaining_web_searches(self.config)
        if remaining_searches <= 0:
            raise BudgetExceededError("No web search budget left for discovery.")

        queries = [
            f"{category} companies in {location} official website",
            f"top {category} {location} contact",
        ][: min(2, remaining_searches)]

        search_results: list[dict[str, str]] = []
        cited_urls: list[str] = []
        searches_done = 0

        for idx, query in enumerate(queries):
            if idx > 0 and self.config.request_delay_seconds > 0:
                self._sleep(min(self.config.request_delay_seconds, 1.5))
            try:
                hits = self._search_fn(query, max(10, count * 3))
                searches_done += 1
                for hit in hits:
                    search_results.append(hit)
                    if hit.get("url"):
                        cited_urls.append(hit["url"])
            except Exception:
                searches_done += 1
                continue

        if not search_results:
            delta = ApiUsageDelta(api_calls=0, web_searches=searches_done, estimated_cost_usd=0.0)
            budget.record(delta)
            return [], delta

        exclude_note = ""
        if exclude_names or exclude_domains:
            exclude_note = (
                f"\nExclude these already-known companies: "
                f"names={(exclude_names or [])[:30]}, domains={(exclude_domains or [])[:30]}."
            )

        system_prompt = (
            "You are Axit Research AI V1, a strict, fact-checked business research assistant.\n"
            "STRICT RULES:\n"
            "1. Select ONLY REAL, currently operating companies directly evidenced in the provided web search results.\n"
            "2. NEVER fabricate, invent, or guess any company name or website URL.\n"
            "3. Prefer companies with their own official website over directories, blogs, or news articles.\n"
            "4. Output ONLY valid JSON matching the requested schema."
        )

        user_prompt = (
            f"From the public web search results below, select up to {count} real companies in the "
            f"'{category}' industry located in '{location}'.{exclude_note}\n\n"
            f"PUBLIC WEB SEARCH RESULTS:\n{json.dumps(search_results[:25], indent=2)}\n\n"
            "Return ONLY a JSON object with this exact schema:\n"
            "{\n"
            '  "companies": [\n'
            "    {\n"
            '      "company_name": "Official company name",\n'
            '      "website": "https://official-website.com or Not Found",\n'
            '      "source_url": "https://url-from-search-results.com",\n'
            '      "discovery_notes": "Short 1-sentence factual reason this matches"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        raw_text, delta = self._call_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            web_searches_done=searches_done,
            cited_urls=cited_urls,
        )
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
    # Stage 2: Deep Public Website + Optional Free Search Verification
    # ------------------------------------------------------------------

    def extract_and_verify_company(
        self,
        candidate: CompanyCandidate,
        category: str,
        location: str,
        website_result: WebsiteResearchResult,
        budget: BudgetState,
    ) -> tuple[CompanyRecord, ApiUsageDelta]:
        """Extract structured company fields from scraped pages + optional DuckDuckGo lookup."""
        budget.check_limits(self.config)

        missing_key_fields = (
            not website_result.succeeded
            or not website_result.emails
            or not website_result.phones
            or not website_result.linkedin_urls
            or not website_result.addresses
        )
        remaining_searches = budget.remaining_web_searches(self.config)

        extra_search_hits: list[dict[str, str]] = []
        cited_urls: list[str] = []
        searches_done = 0

        if missing_key_fields and remaining_searches > 0:
            lookup_queries = [
                f'"{candidate.company_name}" {location} contact email phone address',
                f'"{candidate.company_name}" site:linkedin.com/company',
            ][: min(2, remaining_searches)]

            for idx, q in enumerate(lookup_queries):
                if idx > 0 and self.config.request_delay_seconds > 0:
                    self._sleep(min(self.config.request_delay_seconds, 1.0))
                try:
                    hits = self._search_fn(q, 5)
                    searches_done += 1
                    for hit in hits:
                        extra_search_hits.append(hit)
                        if hit.get("url"):
                            cited_urls.append(hit["url"])
                except Exception:
                    searches_done += 1
                    continue

        system_prompt = (
            "You are Axit Research AI V1, a strictly factual business research analyst.\n"
            "STRICT ANTI-FABRICATION RULES:\n"
            "1. NEVER fabricate, guess, or infer any email, phone, address, or LinkedIn URL.\n"
            "2. Use ONLY publicly available business contact information present in the scraped website data or search results below.\n"
            "3. If a field is not explicitly present in the evidence, set its value to \"Not Found\" and its status to \"Not Found\".\n"
            "4. For LinkedIn, include ONLY an official company page URL (linkedin.com/company/...), never personal profiles.\n"
            "5. Never generate outreach messages or sales copy.\n"
            "6. Allowed verification status values are EXACTLY one of:\n"
            f'   - "{VERIFIED_WEBSITE}"\n'
            f'   - "{VERIFIED_WEB_SEARCH}"\n'
            f'   - "{PARTIALLY_VERIFIED}"\n'
            f'   - "{STATUS_NOT_FOUND}"\n'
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
            f"Extract and verify public business contact information for this real company:\n"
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
            f"ADDITIONAL PUBLIC WEB SEARCH SNIPPETS:\n"
            f"{json.dumps(extra_search_hits[:10], indent=2)}\n\n"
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

        raw_text, delta = self._call_gemini(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            web_searches_done=searches_done,
            cited_urls=cited_urls,
        )
        budget.record(delta)

        parsed = _extract_json_from_text(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object for company extraction.")

        record = ClaudeResearchEngine._apply_verification_guardrails(
            parsed=parsed,
            candidate=candidate,
            website_result=website_result,
            cited_urls=delta.cited_urls,
        )
        return record, delta
