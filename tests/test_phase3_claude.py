"""Phase 3 tests: Claude API web search integration, verification guardrails, and cost caps."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from axit_research.claude_researcher import (
    BudgetExceededError,
    BudgetState,
    ClaudeResearchEngine,
)
from axit_research.config import (
    NOT_FOUND,
    STATUS_NOT_FOUND,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
    ResearchConfig,
)
from axit_research.models import CompanyCandidate
from axit_research.scraper import WebsiteResearchResult


def _make_fake_response(
    json_payload: dict,
    *,
    cited_urls: list[str] | None = None,
    input_tokens: int = 1200,
    output_tokens: int = 350,
    web_searches: int = 2,
) -> SimpleNamespace:
    blocks = []
    if cited_urls:
        blocks.append(
            SimpleNamespace(
                type="web_search_tool_result",
                content=[SimpleNamespace(url=u) for u in cited_urls],
            )
        )
    blocks.append(
        SimpleNamespace(
            type="text",
            text=f"```json\n{json.dumps(json_payload)}\n```",
            citations=[SimpleNamespace(url=u) for u in (cited_urls or [])],
        )
    )
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        server_tool_use=SimpleNamespace(web_search_requests=web_searches),
    )
    return SimpleNamespace(content=blocks, usage=usage)


class FakeAnthropicClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def test_discover_companies_uses_web_search_and_tracks_usage() -> None:
    discovery_payload = {
        "companies": [
            {
                "company_name": "SolarGrid India Pvt Ltd",
                "website": "https://solargrid.in",
                "source_url": "https://solargrid.in",
                "discovery_notes": "Commercial solar installer in Pune.",
            },
            {
                "company_name": "HelioCraft Energy",
                "website": "https://heliocraft.example.in",
                "source_url": "https://heliocraft.example.in",
                "discovery_notes": "Rooftop solar EPC in Pune.",
            },
        ]
    }
    client = FakeAnthropicClient(
        [_make_fake_response(discovery_payload, cited_urls=["https://solargrid.in"], web_searches=3)]
    )
    cfg = ResearchConfig(max_web_searches_per_job=10)
    engine = ClaudeResearchEngine(config=cfg, client=client)
    budget = BudgetState()

    candidates, delta = engine.discover_companies("Solar Energy", "Pune", 2, budget)

    assert len(candidates) == 2
    assert candidates[0].company_name == "SolarGrid India Pvt Ltd"
    assert delta.web_searches == 3
    assert budget.api_calls_used == 1
    assert budget.web_searches_used == 3
    assert budget.estimated_cost_usd > 0
    # Verify official web_search tool was sent to Anthropic API
    assert client.calls[0]["tools"][0]["type"] == "web_search_20250305"


def test_extract_and_verify_guardrails_prevent_false_website_verification() -> None:
    # Simulate a site blocked by robots.txt where Claude accidentally says "Verified (Website)"
    extraction_payload = {
        "company_name": "HelioCraft Energy",
        "company_name_status": VERIFIED_WEBSITE,
        "business_email": "N/A",
        "business_email_status": VERIFIED_WEBSITE,
        "business_phone": "+91-20-1234-5678",
        "business_phone_status": VERIFIED_WEBSITE,
        "website": "https://heliocraft.example.in",
        "website_status": VERIFIED_WEBSITE,
        "address": "Shivajinagar, Pune, India",
        "address_status": VERIFIED_WEB_SEARCH,
        "linkedin_url": "https://www.linkedin.com/in/john-doe-personal",  # personal profile must be rejected
        "linkedin_url_status": VERIFIED_WEB_SEARCH,
        "business_services": "Solar rooftop EPC",
        "business_services_status": VERIFIED_WEB_SEARCH,
        "source_urls": ["https://directory.example/heliocraft"],
        "evidence_notes": "Found via public search.",
    }
    client = FakeAnthropicClient(
        [
            _make_fake_response(
                extraction_payload,
                cited_urls=["https://directory.example/heliocraft"],
                web_searches=1,
            )
        ]
    )
    engine = ClaudeResearchEngine(config=ResearchConfig(), client=client)
    budget = BudgetState()
    candidate = CompanyCandidate(
        company_name="HelioCraft Energy",
        website="https://heliocraft.example.in",
        source_url="https://directory.example/heliocraft",
    )
    blocked_scrape = WebsiteResearchResult(
        base_url="https://heliocraft.example.in",
        blocked_urls=["https://heliocraft.example.in"],
        errors=["Blocked by robots.txt"],
    )

    record, _ = engine.extract_and_verify_company(
        candidate=candidate,
        category="Solar Energy",
        location="Pune",
        website_result=blocked_scrape,
        budget=budget,
    )

    # Missing email normalized to Not Found + Not Found status
    assert record.business_email == NOT_FOUND
    assert record.business_email_status == STATUS_NOT_FOUND
    # Personal LinkedIn URL rejected cleanly
    assert record.linkedin_url == NOT_FOUND
    assert record.linkedin_url_status == STATUS_NOT_FOUND
    # Phone status downgraded from Verified (Website) to Verified (Web Search) since site wasn't scraped
    assert record.business_phone_status == VERIFIED_WEB_SEARCH
    assert "Website access restricted" in record.evidence_notes


def test_budget_guard_blocks_exceeding_limits() -> None:
    cfg = ResearchConfig(max_api_calls_per_job=1, max_cost_usd_per_job=0.50)
    engine = ClaudeResearchEngine(config=cfg, client=FakeAnthropicClient([]))
    budget = BudgetState(api_calls_used=1)

    with pytest.raises(BudgetExceededError):
        engine.discover_companies("IT Services", "Mumbai", 5, budget)
