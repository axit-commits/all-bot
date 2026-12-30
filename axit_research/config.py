"""Configuration, environment variable loading, and safety/cost controls.

All sensitive secrets (ANTHROPIC_API_KEY, GEMINI_API_KEY) are read exclusively
from environment variables or a local .env file that is ignored by Git.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load local .env file if present (never overrides already-set OS env vars)
load_dotenv(override=False)

# Default constant used whenever verified public data is unavailable
NOT_FOUND = "Not Found"

# Verification status values used consistently across every extracted field
VERIFIED_WEBSITE = "Verified (Website)"
VERIFIED_WEB_SEARCH = "Verified (Web Search)"
PARTIALLY_VERIFIED = "Partially Verified"
STATUS_NOT_FOUND = "Not Found"

VALID_VERIFICATION_STATUSES = {
    VERIFIED_WEBSITE,
    VERIFIED_WEB_SEARCH,
    PARTIALLY_VERIFIED,
    STATUS_NOT_FOUND,
}

# Polite User-Agent identifying this research tool when reading public web pages
USER_AGENT = (
    "AxitResearchAI/1.0 (+https://github.com/axit-commits/all-bot; "
    "public-business-research)"
)


@dataclass(frozen=True)
class ResearchConfig:
    """Central settings for AI provider, rate limits, and cost controls."""

    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("AXIT_DB_PATH", "data/axit_research.db"))
    )
    exports_dir: Path = field(
        default_factory=lambda: Path(os.getenv("AXIT_EXPORTS_DIR", "exports"))
    )

    # Provider: "auto", "gemini", or "claude"
    provider: str = field(
        default_factory=lambda: os.getenv("AXIT_PROVIDER", "auto").strip().lower()
    )

    # Default models for each provider
    claude_model: str = field(
        default_factory=lambda: os.getenv(
            "AXIT_CLAUDE_MODEL", "claude-sonnet-4-5-20250929"
        )
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv("AXIT_GEMINI_MODEL", "gemini-2.5-flash")
    )

    # Company count limits (start with 5 for initial validation)
    default_company_count: int = 5
    max_companies_per_job: int = field(
        default_factory=lambda: int(os.getenv("AXIT_DEFAULT_MAX_COMPANIES", "25"))
    )

    # Website scraping politeness & rate-limit settings
    request_delay_seconds: float = field(
        default_factory=lambda: float(os.getenv("AXIT_REQUEST_DELAY_SECONDS", "1.5"))
    )
    request_timeout_seconds: int = field(
        default_factory=lambda: int(os.getenv("AXIT_REQUEST_TIMEOUT_SECONDS", "12"))
    )
    max_pages_per_company: int = field(
        default_factory=lambda: int(os.getenv("AXIT_MAX_PAGES_PER_COMPANY", "3"))
    )
    max_page_text_chars: int = 8000

    # API request & cost control guardrails per research job
    max_api_calls_per_job: int = field(
        default_factory=lambda: int(os.getenv("AXIT_MAX_API_CALLS_PER_JOB", "40"))
    )
    max_web_searches_per_job: int = field(
        default_factory=lambda: int(os.getenv("AXIT_MAX_WEB_SEARCHES_PER_JOB", "30"))
    )
    max_cost_usd_per_job: float = field(
        default_factory=lambda: float(os.getenv("AXIT_MAX_COST_USD_PER_JOB", "2.00"))
    )

    # Conservative pricing estimates for Claude Sonnet + web search ($ USD)
    input_token_cost_per_million: float = 3.00
    output_token_cost_per_million: float = 15.00
    web_search_cost_per_thousand: float = 10.00

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        web_searches: int,
        *,
        provider: str = "claude",
    ) -> float:
        """Calculate an estimated USD cost for budget tracking."""
        if provider == "gemini":
            # Free-tier Gemini + DuckDuckGo has $0 search cost and negligible/free token cost
            return 0.0
        input_cost = (input_tokens / 1_000_000) * self.input_token_cost_per_million
        output_cost = (output_tokens / 1_000_000) * self.output_token_cost_per_million
        search_cost = (web_searches / 1_000) * self.web_search_cost_per_thousand
        return round(input_cost + output_cost + search_cost, 6)

    def resolved_provider(self) -> str:
        """Resolve 'auto' to an available configured provider."""
        if self.provider in {"claude", "gemini"}:
            return self.provider
        if has_anthropic_api_key():
            return "claude"
        if has_gemini_api_key():
            return "gemini"
        return "gemini"


def get_anthropic_api_key() -> str | None:
    """Return the Anthropic API key from environment variables, or None."""
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key or key == "your-anthropic-api-key-here":
        return None
    return key


def has_anthropic_api_key() -> bool:
    """Check whether a non-placeholder Anthropic API key is configured."""
    return get_anthropic_api_key() is not None


def get_gemini_api_key() -> str | None:
    """Return the Gemini / Vertex Express API key from environment variables, or None."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "VERTEX_API_KEY"):
        key = os.getenv(env_name, "").strip()
        if key and key != "your-gemini-api-key-here":
            return key
    return None


def has_gemini_api_key() -> bool:
    """Check whether a non-placeholder Gemini / Vertex Express key is configured."""
    return get_gemini_api_key() is not None


def is_vertex_express_key(api_key: str) -> bool:
    """Vertex AI Express Mode API keys start with 'AQ.'."""
    return api_key.strip().startswith("AQ.")


def should_use_vertex_express(api_key: str) -> bool:
    """Return True when Vertex AI Express Mode should be used for the given key."""
    if os.getenv("AXIT_VERTEX_EXPRESS", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if os.getenv("VERTEX_API_KEY", "").strip() and not os.getenv("GEMINI_API_KEY", "").strip():
        return True
    return is_vertex_express_key(api_key)
