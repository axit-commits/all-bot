"""Data models and normalization helpers for Axit Research AI V1.

Using Python dataclasses keeps the data structure clean, readable, and easy to
inspect at every step of the research pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

from axit_research.config import NOT_FOUND, STATUS_NOT_FOUND

# Common legal entity suffixes stripped only when comparing names for duplicates
_LEGAL_SUFFIX_PATTERN = re.compile(
    r"\b("
    r"inc|incorporated|llc|llp|ltd|limited|pvt|private|corp|corporation|"
    r"co|company|plc|gmbh|s\.a|sa|bv|pty|group|holdings"
    r")\b\.?",
    flags=re.IGNORECASE,
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_today_str() -> str:
    """Return today's UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def normalize_company_name(name: str) -> str:
    """Normalize a company name so near-identical spellings match as duplicates.

    Example: 'Acme Robotics, Pvt. Ltd.' -> 'acme robotics'
    """
    if not name:
        return ""
    cleaned = _LEGAL_SUFFIX_PATTERN.sub(" ", name.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_domain(url: str) -> str:
    """Extract a canonical lowercase domain from a URL for duplicate checks.

    Example: 'https://www.Example.com/contact/' -> 'example.com'
    """
    if not url or url.strip().lower() == NOT_FOUND.lower():
        return ""
    raw = url.strip()
    if "://" not in raw:
        raw = f"https://{raw}"
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower().strip()
    if host.startswith("www."):
        host = host[4:]
    return host


@dataclass
class CompanyCandidate:
    """A real company discovered during Phase 1 (Discovery) awaiting deep research."""

    company_name: str
    website: str = NOT_FOUND
    source_url: str = NOT_FOUND
    discovery_notes: str = ""
    candidate_id: int | None = None
    job_id: int | None = None
    status: str = "queued"


@dataclass
class CompanyRecord:
    """Fully researched company profile with field-level verification statuses."""

    company_name: str
    business_email: str = NOT_FOUND
    business_phone: str = NOT_FOUND
    website: str = NOT_FOUND
    address: str = NOT_FOUND
    linkedin_url: str = NOT_FOUND
    business_services: str = NOT_FOUND
    source_urls: list[str] = field(default_factory=list)

    # Field-level verification status for every extracted attribute
    company_name_status: str = STATUS_NOT_FOUND
    business_email_status: str = STATUS_NOT_FOUND
    business_phone_status: str = STATUS_NOT_FOUND
    website_status: str = STATUS_NOT_FOUND
    address_status: str = STATUS_NOT_FOUND
    linkedin_url_status: str = STATUS_NOT_FOUND
    business_services_status: str = STATUS_NOT_FOUND

    evidence_notes: str = ""
    research_date: str = field(default_factory=utc_today_str)
    job_id: int | None = None
    record_id: int | None = None

    @property
    def normalized_name(self) -> str:
        return normalize_company_name(self.company_name)

    @property
    def normalized_domain(self) -> str:
        return normalize_domain(self.website)

    def deduplicated_source_urls(self) -> list[str]:
        """Return clean, unique HTTP(S) evidence URLs in original order."""
        seen: set[str] = set()
        clean: list[str] = []
        for url in self.source_urls:
            if not url:
                continue
            item = url.strip()
            if item.lower().startswith(("http://", "https://")) and item not in seen:
                seen.add(item)
                clean.append(item)
        return clean

    def to_export_dict(self) -> dict[str, str]:
        """Convert to a flat dictionary suited for Pandas, CSV, and Excel export."""
        sources = self.deduplicated_source_urls()
        return {
            "Company Name": self.company_name or NOT_FOUND,
            "Company Name Status": self.company_name_status,
            "Business Email": self.business_email or NOT_FOUND,
            "Email Status": self.business_email_status,
            "Business Phone": self.business_phone or NOT_FOUND,
            "Phone Status": self.business_phone_status,
            "Website": self.website or NOT_FOUND,
            "Website Status": self.website_status,
            "Address": self.address or NOT_FOUND,
            "Address Status": self.address_status,
            "LinkedIn URL": self.linkedin_url or NOT_FOUND,
            "LinkedIn Status": self.linkedin_url_status,
            "Business Services": self.business_services or NOT_FOUND,
            "Services Status": self.business_services_status,
            "Source URLs": " | ".join(sources) if sources else NOT_FOUND,
            "Evidence Notes": self.evidence_notes or "",
            "Research Date": self.research_date,
        }


@dataclass
class ResearchJob:
    """Represents a single user-initiated research run."""

    category: str
    location: str
    requested_count: int
    status: str = "pending"
    job_id: int | None = None
    discovered_count: int = 0
    researched_count: int = 0
    duplicates_skipped: int = 0
    api_calls_used: int = 0
    web_searches_used: int = 0
    input_tokens_used: int = 0
    output_tokens_used: int = 0
    estimated_cost_usd: float = 0.0
    error_message: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    completed_at: str | None = None


@dataclass
class ResearchLogEntry:
    """A single timestamped progress or diagnostic event for a research job."""

    job_id: int
    level: str
    step: str
    message: str
    created_at: str = field(default_factory=utc_now_iso)
    log_id: int | None = None
