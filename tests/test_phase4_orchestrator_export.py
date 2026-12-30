"""Phase 4 tests: Orchestrator lifecycle (pause, resume, stop, dedupe) & CSV/Excel exports."""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pandas as pd

from axit_research.claude_researcher import ApiUsageDelta, BudgetState
from axit_research.config import (
    NOT_FOUND,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
    ResearchConfig,
)
from axit_research.database import ResearchDatabase
from axit_research.exporter import (
    export_to_csv_bytes,
    export_to_excel_bytes,
    export_to_excel_file,
)
from axit_research.models import CompanyCandidate, CompanyRecord
from axit_research.orchestrator import ResearchOrchestrator, _JobSignal
from axit_research.scraper import WebsiteResearchResult


class StubScraper:
    def research_website(self, website_url: str) -> WebsiteResearchResult:
        return WebsiteResearchResult(
            base_url=website_url,
            pages_visited=[website_url, f"{website_url}/contact"],
            emails=[f"info@{website_url.replace('https://', '')}"],
            phones=["+91-20-4444-1111"],
            linkedin_urls=[f"https://www.linkedin.com/company/{website_url.split('//')[1].split('.')[0]}"],
            addresses=["Pune, Maharashtra, India"],
            combined_text="Public company page content",
        )


class StubClaudeEngine:
    def __init__(self, signal_to_pause_after: tuple[_JobSignal, int] | None = None) -> None:
        self.extract_calls = 0
        self.discover_calls = 0
        self._pause_hook = signal_to_pause_after

    def discover_companies(self, category, location, count, budget: BudgetState, **kwargs):
        self.discover_calls += 1
        delta = ApiUsageDelta(api_calls=1, web_searches=2, input_tokens=500, output_tokens=200, estimated_cost_usd=0.0245)
        budget.record(delta)
        candidates = [
            CompanyCandidate(
                company_name=f"Real Solar Co {i}",
                website=f"https://realsolar{i}.in",
                source_url=f"https://realsolar{i}.in",
            )
            for i in range(1, count + 1)
        ]
        return candidates, delta

    def extract_and_verify_company(self, candidate, category, location, website_result, budget: BudgetState):
        self.extract_calls += 1
        if self._pause_hook is not None:
            sig, trigger_at = self._pause_hook
            if self.extract_calls == trigger_at:
                sig.pause_requested.set()

        delta = ApiUsageDelta(api_calls=1, web_searches=0, input_tokens=800, output_tokens=250, estimated_cost_usd=0.00615)
        budget.record(delta)
        rec = CompanyRecord(
            company_name=candidate.company_name,
            business_email=website_result.emails[0] if website_result.emails else NOT_FOUND,
            business_phone=website_result.phones[0] if website_result.phones else NOT_FOUND,
            website=candidate.website,
            address=website_result.addresses[0] if website_result.addresses else NOT_FOUND,
            linkedin_url=website_result.linkedin_urls[0] if website_result.linkedin_urls else NOT_FOUND,
            business_services="Commercial solar EPC and O&M",
            source_urls=list(website_result.pages_visited),
            company_name_status=VERIFIED_WEBSITE,
            business_email_status=VERIFIED_WEBSITE,
            business_phone_status=VERIFIED_WEBSITE,
            website_status=VERIFIED_WEBSITE,
            address_status=VERIFIED_WEB_SEARCH,
            linkedin_url_status=VERIFIED_WEBSITE,
            business_services_status=VERIFIED_WEBSITE,
            evidence_notes="Verified from public website.",
        )
        return rec, delta


def test_orchestrator_pause_resume_and_exports(tmp_path: Path) -> None:
    db = ResearchDatabase(tmp_path / "orch.db")
    cfg = ResearchConfig(db_path=tmp_path / "orch.db")

    # 1. Create a 5-company job and trigger pause after company #2
    job = db.create_job("Solar Energy", "Pune, India", requested_count=5)
    assert job.job_id is not None

    sig = _JobSignal()
    stub_engine = StubClaudeEngine(signal_to_pause_after=(sig, 2))
    orch = ResearchOrchestrator(
        db=db,
        config=cfg,
        scraper=StubScraper(),  # type: ignore[arg-type]
        engine_factory=lambda: stub_engine,  # type: ignore[arg-type]
    )

    paused_job = orch.run_job(job.job_id, signal=sig)
    assert paused_job.status == "paused"
    assert paused_job.researched_count == 2
    assert len(db.get_pending_candidates(job.job_id)) == 3
    assert stub_engine.discover_calls == 1

    # 2. Resume the paused job — must NOT re-run discovery and must finish remaining 3 companies
    resumed_engine = StubClaudeEngine()
    orch._engine_factory = lambda: resumed_engine  # type: ignore[assignment]
    completed_job = orch.run_job(job.job_id)

    assert completed_job.status == "completed"
    assert completed_job.researched_count == 5
    assert resumed_engine.discover_calls == 0  # Reused saved checkpoint!
    assert resumed_engine.extract_calls == 3

    companies = db.get_companies_for_job(job.job_id)
    assert len(companies) == 5

    # 3. Verify deduplication on a second job returning the same companies
    job2 = db.create_job("Solar Energy", "Pune, India", requested_count=5)
    assert job2.job_id is not None
    done_job2 = orch.run_job(job2.job_id, dedupe_globally=True)
    assert done_job2.status == "completed"
    assert done_job2.researched_count == 0
    assert done_job2.duplicates_skipped == 5

    # 4. Verify CSV & Excel exports
    csv_bytes = export_to_csv_bytes(companies)
    df = pd.read_csv(io.BytesIO(csv_bytes))
    assert len(df) == 5
    assert "Company Name" in df.columns
    assert "Email Status" in df.columns
    assert "Source URLs" in df.columns

    xlsx_path = export_to_excel_file(companies, tmp_path / "out.xlsx", job=completed_job)
    assert xlsx_path.exists()
    wb = openpyxl.load_workbook(io.BytesIO(export_to_excel_bytes(companies, job=completed_job)))
    assert "Companies" in wb.sheetnames
    assert "Research Summary" in wb.sheetnames
    assert wb["Companies"].max_row == 6  # 1 header + 5 companies
