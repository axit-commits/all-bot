"""Ethical public website scraper built with Requests and BeautifulSoup.

Strict compliance rules enforced here:
- Checks robots.txt before fetching any page on a domain.
- Enforces per-domain rate limiting (delay between requests).
- Stops immediately on HTTP 401/403/429/451 (never bypasses restrictions).
- Fetches only public company pages (homepage + up to 2 Contact/About pages).
- Extracts only observable facts; never invents missing contact details.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from axit_research.config import NOT_FOUND, USER_AGENT, ResearchConfig
from axit_research.models import normalize_domain

# Regex patterns tuned for public business contact extraction
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,10}\b")
_PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.\-]?)?"
    r"(?:\(?\d{2,5}\)?[\s.\-]?)"
    r"\d{3,5}[\s.\-]?\d{3,5}(?:[\s.\-]?\d{1,4})?"
)
_LINKEDIN_COMPANY_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/company/[A-Za-z0-9\-_%]+/?",
    flags=re.IGNORECASE,
)

# Domains/extensions commonly mistaken for emails in HTML templates
_IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "sentry.io",
    "wixpress.com",
    "yourdomain.com",
    "domain.com",
    "email.com",
    "test.com",
}
_IGNORED_EMAIL_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".css",
    ".js",
)

# Internal link keywords likely to contain public contact or service details
_PRIORITY_LINK_KEYWORDS = (
    "contact",
    "about",
    "services",
    "company",
    "reach-us",
    "get-in-touch",
    "locations",
)


@dataclass
class ScrapedPage:
    """Result of fetching a single public web page."""

    url: str
    status_code: int | None = None
    allowed: bool = True
    error: str = ""
    title: str = ""
    meta_description: str = ""
    text_snippet: str = ""
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    addresses: list[str] = field(default_factory=list)


@dataclass
class WebsiteResearchResult:
    """Aggregated findings from scraping up to N public pages of a company site."""

    base_url: str
    pages_visited: list[str] = field(default_factory=list)
    blocked_urls: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    addresses: list[str] = field(default_factory=list)
    combined_text: str = ""

    @property
    def succeeded(self) -> bool:
        return len(self.pages_visited) > 0


def _clean_unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def _is_valid_business_email(email: str) -> bool:
    lower = email.strip().lower()
    if "@" not in lower or len(lower) > 100:
        return False
    if any(lower.endswith(ext) for ext in _IGNORED_EMAIL_EXTENSIONS):
        return False
    domain = lower.split("@", 1)[1]
    if domain in _IGNORED_EMAIL_DOMAINS:
        return False
    return True


def _is_plausible_phone(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    # Standard business phone numbers typically have 8 to 15 digits
    if not (8 <= len(digits) <= 15):
        return False
    # Reject strings that look like calendar dates (e.g. 2025-12-30)
    if re.fullmatch(r"(19|20)\d{2}[\-/]\d{2}[\-/]\d{2}", raw.strip()):
        return False
    # Reject repeated identical digits like 00000000
    if len(set(digits)) <= 2:
        return False
    return True


class PublicWebsiteScraper:
    """Polite scraper that respects robots.txt, rate limits, and HTTP status codes."""

    def __init__(
        self,
        config: ResearchConfig | None = None,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or ResearchConfig()
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        self._sleep = sleep_fn
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._last_request_by_domain: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Politeness: robots.txt & Rate Limiting
    # ------------------------------------------------------------------

    def _respect_rate_limit(self, domain: str) -> None:
        """Wait if we recently requested a page on the same domain."""
        if not domain or self.config.request_delay_seconds <= 0:
            return
        last_ts = self._last_request_by_domain.get(domain)
        now = time.monotonic()
        if last_ts is not None:
            elapsed = now - last_ts
            remaining = self.config.request_delay_seconds - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_by_domain[domain] = time.monotonic()

    def is_allowed_by_robots(self, url: str) -> bool:
        """Check the target site's robots.txt before fetching a page."""
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False

        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots_cache:
            robots_url = f"{origin}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)
            try:
                self._respect_rate_limit(normalize_domain(origin))
                resp = self.session.get(
                    robots_url,
                    timeout=min(self.config.request_timeout_seconds, 8),
                    allow_redirects=True,
                )
                if resp.status_code == 200 and resp.text:
                    parser.parse(resp.text.splitlines())
                    self._robots_cache[origin] = parser
                elif resp.status_code in {401, 403}:
                    # Explicit access denial on robots.txt -> treat site as restricted
                    parser.parse(["User-agent: *", "Disallow: /"])
                    self._robots_cache[origin] = parser
                else:
                    # 404 or no robots.txt means default allow for public pages
                    self._robots_cache[origin] = None
            except requests.RequestException:
                # If robots.txt cannot be reached transiently, let fetch handle errors
                self._robots_cache[origin] = None

        cached = self._robots_cache[origin]
        if cached is None:
            return True
        return cached.can_fetch(USER_AGENT, url) and cached.can_fetch("*", url)

    # ------------------------------------------------------------------
    # Single-page Fetching & Parsing
    # ------------------------------------------------------------------

    def fetch_page(self, url: str) -> ScrapedPage:
        """Fetch and parse one public HTML page using BeautifulSoup."""
        if not self.is_allowed_by_robots(url):
            return ScrapedPage(
                url=url,
                allowed=False,
                error="Blocked by robots.txt",
            )

        domain = normalize_domain(url)
        self._respect_rate_limit(domain)

        try:
            resp = self.session.get(
                url,
                timeout=self.config.request_timeout_seconds,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            return ScrapedPage(
                url=url,
                allowed=True,
                error=f"Network error: {type(exc).__name__}",
            )

        if resp.status_code in {401, 403, 429, 451}:
            return ScrapedPage(
                url=resp.url or url,
                status_code=resp.status_code,
                allowed=False,
                error=f"Access restricted (HTTP {resp.status_code})",
            )

        if resp.status_code >= 400:
            return ScrapedPage(
                url=resp.url or url,
                status_code=resp.status_code,
                allowed=True,
                error=f"HTTP {resp.status_code}",
            )

        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type and "application/xhtml" not in content_type and content_type:
            return ScrapedPage(
                url=resp.url or url,
                status_code=resp.status_code,
                allowed=True,
                error=f"Non-HTML content ({content_type})",
            )

        return self.parse_html(resp.url or url, resp.text, status_code=resp.status_code)

    def parse_html(
        self,
        url: str,
        html: str,
        *,
        status_code: int = 200,
    ) -> ScrapedPage:
        """Extract observable business contact facts from raw HTML."""
        soup = BeautifulSoup(html, "html.parser")

        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
        if meta_tag and meta_tag.get("content"):
            meta_desc = str(meta_tag["content"]).strip()

        emails: list[str] = []
        phones: list[str] = []
        linkedin_urls: list[str] = []
        addresses: list[str] = []

        # 1. Inspect explicit links (mailto:, tel:, linkedin.com/company/)
        for anchor in soup.find_all("a", href=True):
            href = str(anchor["href"]).strip()
            lower_href = href.lower()
            if lower_href.startswith("mailto:"):
                raw_email = href[7:].split("?", 1)[0].strip()
                if _is_valid_business_email(raw_email):
                    emails.append(raw_email)
            elif lower_href.startswith("tel:"):
                raw_phone = href[4:].split("?", 1)[0].strip()
                if _is_plausible_phone(raw_phone):
                    phones.append(raw_phone)
            elif "linkedin.com/company/" in lower_href:
                match = _LINKEDIN_COMPANY_RE.search(href)
                if match:
                    linkedin_urls.append(match.group(0).rstrip("/"))

        # 2. Inspect structured JSON-LD (schema.org Organization / LocalBusiness)
        for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
            raw_json = script.string or script.get_text() or ""
            self._extract_jsonld_contacts(raw_json, emails, phones, linkedin_urls, addresses)

        # 3. Inspect <address> HTML elements
        for addr_tag in soup.find_all("address"):
            addr_text = re.sub(r"\s+", " ", addr_tag.get_text(" ", strip=True)).strip()
            if 8 <= len(addr_text) <= 240:
                addresses.append(addr_text)

        # 4. Extract clean visible text for regex scanning and Claude analysis
        for unwanted in soup(["script", "style", "noscript", "svg", "iframe"]):
            unwanted.decompose()

        visible_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()

        for match in _EMAIL_RE.findall(visible_text):
            if _is_valid_business_email(match):
                emails.append(match)

        for match in _PHONE_RE.findall(visible_text):
            cleaned_phone = match.strip()
            if _is_plausible_phone(cleaned_phone):
                phones.append(cleaned_phone)

        for match in _LINKEDIN_COMPANY_RE.findall(visible_text):
            linkedin_urls.append(match.rstrip("/"))

        snippet = visible_text[: self.config.max_page_text_chars]

        return ScrapedPage(
            url=url,
            status_code=status_code,
            allowed=True,
            title=title,
            meta_description=meta_desc,
            text_snippet=snippet,
            emails=_clean_unique(emails),
            phones=_clean_unique(phones),
            linkedin_urls=_clean_unique(linkedin_urls),
            addresses=_clean_unique(addresses),
        )

    def _extract_jsonld_contacts(
        self,
        raw_json: str,
        emails: list[str],
        phones: list[str],
        linkedin_urls: list[str],
        addresses: list[str],
    ) -> None:
        """Pull contact info from schema.org JSON-LD blocks when present."""
        try:
            data = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError):
            return

        nodes: list[dict] = []
        if isinstance(data, dict):
            nodes.append(data)
            if isinstance(data.get("@graph"), list):
                nodes.extend(n for n in data["@graph"] if isinstance(n, dict))
        elif isinstance(data, list):
            nodes.extend(n for n in data if isinstance(n, dict))

        for node in nodes:
            email = node.get("email")
            if isinstance(email, str):
                cleaned = email.replace("mailto:", "").strip()
                if _is_valid_business_email(cleaned):
                    emails.append(cleaned)

            phone = node.get("telephone")
            if isinstance(phone, str) and _is_plausible_phone(phone):
                phones.append(phone.strip())

            same_as = node.get("sameAs")
            if isinstance(same_as, str):
                same_as = [same_as]
            if isinstance(same_as, list):
                for item in same_as:
                    if isinstance(item, str) and "linkedin.com/company/" in item.lower():
                        m = _LINKEDIN_COMPANY_RE.search(item)
                        if m:
                            linkedin_urls.append(m.group(0).rstrip("/"))

            addr = node.get("address")
            if isinstance(addr, str) and len(addr.strip()) >= 8:
                addresses.append(addr.strip())
            elif isinstance(addr, dict):
                parts = [
                    str(addr.get(k, "")).strip()
                    for k in ("streetAddress", "addressLocality", "addressRegion", "postalCode", "addressCountry")
                    if addr.get(k)
                ]
                joined = ", ".join(p for p in parts if p)
                if len(joined) >= 8:
                    addresses.append(joined)

    # ------------------------------------------------------------------
    # Multi-page Public Company Research
    # ------------------------------------------------------------------

    def _find_internal_contact_links(self, base_url: str, html: str, limit: int) -> list[str]:
        """Discover up to `limit` high-value internal pages (Contact, About, Services)."""
        if limit <= 0:
            return []
        soup = BeautifulSoup(html, "html.parser")
        base_domain = normalize_domain(base_url)
        scored: list[tuple[int, str]] = []
        seen: set[str] = {base_url.rstrip("/")}

        for anchor in soup.find_all("a", href=True):
            href = str(anchor["href"]).strip()
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            full_url = urljoin(base_url, href).split("#", 1)[0]
            if normalize_domain(full_url) != base_domain:
                continue
            norm_url = full_url.rstrip("/")
            if norm_url in seen:
                continue

            link_text = anchor.get_text(" ", strip=True).lower()
            path_lower = urlparse(full_url).path.lower()
            score = 0
            for idx, kw in enumerate(_PRIORITY_LINK_KEYWORDS):
                if kw in path_lower or kw in link_text:
                    # Prefer contact first, then about, then services
                    score = max(score, len(_PRIORITY_LINK_KEYWORDS) - idx)
            if score > 0:
                seen.add(norm_url)
                scored.append((score, full_url))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [url for _, url in scored[:limit]]

    def research_website(self, website_url: str) -> WebsiteResearchResult:
        """Research a company's public website (homepage + Contact/About pages).

        Respects max_pages_per_company, robots.txt, and rate limits.
        """
        if not website_url or website_url.strip().lower() == NOT_FOUND.lower():
            return WebsiteResearchResult(base_url=NOT_FOUND, errors=["No website URL provided"])

        url = website_url.strip()
        if "://" not in url:
            url = f"https://{url}"

        result = WebsiteResearchResult(base_url=url)

        # Fetch homepage first so we can inspect its internal Contact/About links
        if not self.is_allowed_by_robots(url):
            result.blocked_urls.append(url)
            result.errors.append(f"Blocked by robots.txt: {url}")
            return result

        domain = normalize_domain(url)
        self._respect_rate_limit(domain)

        try:
            resp = self.session.get(
                url,
                timeout=self.config.request_timeout_seconds,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            result.errors.append(f"Could not reach {url}: {type(exc).__name__}")
            return result

        if resp.status_code in {401, 403, 429, 451}:
            result.blocked_urls.append(resp.url or url)
            result.errors.append(f"Access restricted (HTTP {resp.status_code}) on {url}")
            return result

        if resp.status_code >= 400:
            result.errors.append(f"HTTP {resp.status_code} on {url}")
            return result

        final_home_url = resp.url or url
        home_page = self.parse_html(final_home_url, resp.text, status_code=resp.status_code)
        pages = [home_page]
        result.pages_visited.append(final_home_url)

        # Fetch up to (max_pages_per_company - 1) internal Contact/About/Services pages
        extra_budget = max(0, self.config.max_pages_per_company - 1)
        sub_links = self._find_internal_contact_links(final_home_url, resp.text, extra_budget)
        for sub_url in sub_links:
            sub_page = self.fetch_page(sub_url)
            if not sub_page.allowed:
                result.blocked_urls.append(sub_url)
                result.errors.append(f"{sub_page.error}: {sub_url}")
                continue
            if sub_page.error:
                result.errors.append(f"{sub_page.error}: {sub_url}")
                continue
            result.pages_visited.append(sub_page.url)
            pages.append(sub_page)

        # Merge findings across visited public pages
        emails: list[str] = []
        phones: list[str] = []
        linkedins: list[str] = []
        addresses: list[str] = []
        text_blocks: list[str] = []

        for page in pages:
            emails.extend(page.emails)
            phones.extend(page.phones)
            linkedins.extend(page.linkedin_urls)
            addresses.extend(page.addresses)
            header = f"[SOURCE PAGE: {page.url}]"
            if page.title:
                header += f"\nTitle: {page.title}"
            if page.meta_description:
                header += f"\nDescription: {page.meta_description}"
            text_blocks.append(f"{header}\n{page.text_snippet}")

        result.emails = _clean_unique(emails)
        result.phones = _clean_unique(phones)
        result.linkedin_urls = _clean_unique(linkedins)
        result.addresses = _clean_unique(addresses)
        result.combined_text = "\n\n".join(text_blocks)[: self.config.max_page_text_chars * 2]
        return result
