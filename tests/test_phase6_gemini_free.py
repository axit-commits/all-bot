"""Phase 6 tests: Gemini + free DuckDuckGo search backend and Vertex Express key detection."""

from __future__ import annotations

import json
from types import SimpleNamespace

from axit_research.claude_researcher import BudgetState
from axit_research.config import (
    NOT_FOUND,
    STATUS_NOT_FOUND,
    VERIFIED_WEBSITE,
    ResearchConfig,
    is_vertex_express_key,
)
from axit_research.gemini_researcher import GeminiFreeResearchEngine
from axit_research.models import CompanyCandidate
from axit_research.scraper import WebsiteResearchResult


class FakeGeminiClient:
    def __init__(self, payloads: list[dict]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        self.calls.append(kwargs)
        data = self._payloads.pop(0)
        return SimpleNamespace(
            text=json.dumps(data),
            usage_metadata=SimpleNamespace(
                prompt_token_count=900,
                candidates_token_count=250,
            ),
        )


def test_vertex_express_key_detection() -> None:
    assert is_vertex_express_key("AQ.sample_express_token") is True
    assert is_vertex_express_key("AIzaSySampleStudioKey") is False


def test_gemini_free_discovery_and_extraction() -> None:
    discovery_json = {
        "companies": [
            {
                "company_name": "SunRay Pune Pvt Ltd",
                "website": "https://sunraypune.in",
                "source_url": "https://sunraypune.in",
                "discovery_notes": "Solar EPC company in Pune.",
            }
        ]
    }
    extraction_json = {
        "company_name": "SunRay Pune Pvt Ltd",
        "company_name_status": VERIFIED_WEBSITE,
        "business_email": "contact@sunraypune.in",
        "business_email_status": VERIFIED_WEBSITE,
        "business_phone": "unknown",
        "business_phone_status": VERIFIED_WEBSITE,
        "website": "https://sunraypune.in",
        "website_status": VERIFIED_WEBSITE,
        "address": "Kothrud, Pune, Maharashtra",
        "address_status": VERIFIED_WEBSITE,
        "linkedin_url": "https://www.linkedin.com/company/sunray-pune",
        "linkedin_url_status": VERIFIED_WEBSITE,
        "business_services": "Rooftop solar installation",
        "business_services_status": VERIFIED_WEBSITE,
        "source_urls": ["https://sunraypune.in/contact"],
        "evidence_notes": "Extracted from official site.",
    }

    fake_search_hits = [
        {
            "title": "SunRay Pune - Commercial Solar",
            "url": "https://sunraypune.in",
            "snippet": "Leading solar installer in Pune.",
        }
    ]

    cfg = ResearchConfig(provider="gemini", request_delay_seconds=0.0)
    engine = GeminiFreeResearchEngine(
        config=cfg,
        client=FakeGeminiClient([discovery_json, extraction_json]),
        search_fn=lambda q, n: fake_search_hits,
        sleep_fn=lambda _: None,
    )
    budget = BudgetState()

    candidates, disc_delta = engine.discover_companies("Solar Energy", "Pune", 1, budget)
    assert len(candidates) == 1
    assert candidates[0].company_name == "SunRay Pune Pvt Ltd"
    assert disc_delta.estimated_cost_usd == 0.0
    assert disc_delta.web_searches >= 1

    scrape = WebsiteResearchResult(
        base_url="https://sunraypune.in",
        pages_visited=["https://sunraypune.in", "https://sunraypune.in/contact"],
        emails=["contact@sunraypune.in"],
        phones=[],
        linkedin_urls=["https://www.linkedin.com/company/sunray-pune"],
        addresses=["Kothrud, Pune, Maharashtra"],
        combined_text="SunRay Pune Pvt Ltd contact@sunraypune.in Kothrud, Pune",
    )

    rec, ext_delta = engine.extract_and_verify_company(
        candidate=CompanyCandidate(
            company_name="SunRay Pune Pvt Ltd",
            website="https://sunraypune.in",
            source_url="https://sunraypune.in",
        ),
        category="Solar Energy",
        location="Pune",
        website_result=scrape,
        budget=budget,
    )

    assert ext_delta.estimated_cost_usd == 0.0
    assert rec.business_email == "contact@sunraypune.in"
    assert rec.business_email_status == VERIFIED_WEBSITE
    # Missing phone normalized cleanly to Not Found
    assert rec.business_phone == NOT_FOUND
    assert rec.business_phone_status == STATUS_NOT_FOUND
    assert rec.linkedin_url == "https://www.linkedin.com/company/sunray-pune"
