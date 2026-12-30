"""Phase 1 tests: Configuration, data normalization, and SQLite database layer."""

from __future__ import annotations

from pathlib import Path

from axit_research.config import NOT_FOUND, VERIFIED_WEBSITE, ResearchConfig
from axit_research.database import ResearchDatabase
from axit_research.models import (
    CompanyCandidate,
    CompanyRecord,
    normalize_company_name,
    normalize_domain,
)


def test_normalization_helpers() -> None:
    assert normalize_company_name("Acme Robotics, Pvt. Ltd.") == "acme robotics"
    assert normalize_company_name("ACME  Robotics Inc.") == "acme robotics"
    assert normalize_domain("https://www.Example.com/contact?ref=1") == "example.com"
    assert normalize_domain("example.org/about") == "example.org"
    assert normalize_domain(NOT_FOUND) == ""


def test_cost_estimation() -> None:
    cfg = ResearchConfig()
    cost = cfg.estimate_cost_usd(
        input_tokens=10_000,
        output_tokens=2_000,
        web_searches=5,
    )
    # 0.03 (input) + 0.03 (output) + 0.05 (searches) = 0.11
    assert cost == 0.11


def test_database_jobs_candidates_and_deduplication(tmp_path: Path) -> None:
    db = ResearchDatabase(tmp_path / "test_research.db")

    # 1. Create a research job
    job = db.create_job(category="Solar Energy", location="Pune, India", requested_count=5)
    assert job.job_id is not None
    assert job.status == "pending"
    assert job.requested_count == 5

    # 2. Add discovered candidates (including a duplicate variant that must be skipped)
    candidates = [
        CompanyCandidate(
            company_name="SunPeak Energy Pvt. Ltd.",
            website="https://www.sunpeakenergy.in",
            source_url="https://sunpeakenergy.in",
        ),
        CompanyCandidate(
            company_name="SunPeak Energy Limited",  # duplicate normalized name
            website="https://sunpeakenergy.in/contact",  # duplicate normalized domain
            source_url="https://sunpeakenergy.in/contact",
        ),
        CompanyCandidate(
            company_name="BrightGrid Solar",
            website="https://brightgridsolar.com",
            source_url="https://brightgridsolar.com",
        ),
    ]
    added = db.add_candidates(job.job_id, candidates)
    assert len(added) == 2

    pending = db.get_pending_candidates(job.job_id)
    assert len(pending) == 2
    assert pending[0].company_name == "SunPeak Energy Pvt. Ltd."

    # 3. Save a researched company and verify duplicate detection
    rec = CompanyRecord(
        company_name="SunPeak Energy Pvt. Ltd.",
        business_email="info@sunpeakenergy.in",
        business_phone="+91-20-5555-1234",
        website="https://www.sunpeakenergy.in",
        address="Baner Road, Pune, Maharashtra",
        linkedin_url="https://www.linkedin.com/company/sunpeak-energy",
        business_services="Rooftop solar installation and maintenance",
        source_urls=["https://www.sunpeakenergy.in", "https://www.sunpeakenergy.in/contact"],
        company_name_status=VERIFIED_WEBSITE,
        business_email_status=VERIFIED_WEBSITE,
        business_phone_status=VERIFIED_WEBSITE,
        website_status=VERIFIED_WEBSITE,
        address_status=VERIFIED_WEBSITE,
        linkedin_url_status=VERIFIED_WEBSITE,
        business_services_status=VERIFIED_WEBSITE,
    )
    saved, inserted = db.save_company(job.job_id, rec)
    assert inserted is True
    assert saved.record_id is not None

    # Duplicate by domain or legal suffix variant should be caught
    dup_rec = CompanyRecord(
        company_name="SunPeak Energy",
        website="https://sunpeakenergy.in/about",
    )
    existing, inserted_dup = db.save_company(job.job_id, dup_rec)
    assert inserted_dup is False
    assert existing.record_id == saved.record_id

    # 4. Update metrics, logs, and pause/resume status
    db.update_job_status(job.job_id, "paused")
    db.increment_job_metrics(
        job.job_id,
        discovered_delta=2,
        researched_delta=1,
        duplicates_delta=1,
        api_calls_delta=2,
        web_searches_delta=3,
        input_tokens_delta=1500,
        output_tokens_delta=400,
        cost_usd_delta=0.04,
    )
    db.add_log(job.job_id, "Paused by user after 1 company", level="INFO", step="control")

    refreshed = db.get_job(job.job_id)
    assert refreshed is not None
    assert refreshed.status == "paused"
    assert refreshed.researched_count == 1
    assert refreshed.duplicates_skipped == 1
    assert refreshed.web_searches_used == 3

    logs = db.get_logs_for_job(job.job_id)
    assert len(logs) == 1
    assert logs[0].step == "control"
