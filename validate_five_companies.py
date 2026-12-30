"""CLI validation script: test Axit Research AI V1 live on 5 real companies.

Usage (Free Gemini Tier):
    export GEMINI_API_KEY="AIza... or AQ..."
    python validate_five_companies.py --provider gemini --category "Solar Energy Companies" --location "Pune, India"

Usage (Claude API):
    export ANTHROPIC_API_KEY="sk-ant-..."
    python validate_five_companies.py --provider claude --category "Solar Energy Companies" --location "Pune, India"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from axit_research import APP_NAME
from axit_research.config import (
    ResearchConfig,
    has_anthropic_api_key,
    has_gemini_api_key,
)
from axit_research.database import ResearchDatabase
from axit_research.exporter import export_to_csv_file, export_to_excel_file
from axit_research.orchestrator import ResearchOrchestrator


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"{APP_NAME} — 5-Company Live Validation Runner"
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "claude"],
        default="auto",
        help="AI research provider to use (default: auto-detect from environment)",
    )
    parser.add_argument(
        "--category",
        default="Solar Energy Companies",
        help="Business category / industry to research",
    )
    parser.add_argument(
        "--location",
        default="Pune, India",
        help="Target city/region/country",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Number of companies to validate (default: 5)",
    )
    args = parser.parse_args()

    cfg = ResearchConfig(provider=args.provider)
    resolved = cfg.resolved_provider()

    if resolved == "claude" and not has_anthropic_api_key():
        print(
            "ERROR: ANTHROPIC_API_KEY is not set for provider='claude'.",
            file=sys.stderr,
        )
        return 1
    if resolved == "gemini" and not has_gemini_api_key():
        print(
            "ERROR: GEMINI_API_KEY is not set for provider='gemini'.\n"
            "Get a free key at https://aistudio.google.com/app/api-keys and export GEMINI_API_KEY.",
            file=sys.stderr,
        )
        return 1

    db = ResearchDatabase(cfg.db_path)
    orch = ResearchOrchestrator(db=db, config=cfg)

    model_name = cfg.gemini_model if resolved == "gemini" else cfg.claude_model
    print(f"=== {APP_NAME} — Live Validation ({args.count} companies) ===")
    print(f"Provider : {resolved}")
    print(f"Model    : {model_name}")
    print(f"Category : {args.category}")
    print(f"Location : {args.location}")
    print("-" * 60)

    job = db.create_job(args.category, args.location, args.count)
    assert job.job_id is not None

    finished = orch.run_job(job.job_id, dedupe_globally=False)

    print("\n--- Execution Logs ---")
    for entry in db.get_logs_for_job(job.job_id):
        print(f"[{entry.created_at}] [{entry.level:<7}] [{entry.step:<13}] {entry.message}")

    companies = db.get_companies_for_job(job.job_id)
    print("\n--- Researched Companies Summary ---")
    for idx, comp in enumerate(companies, start=1):
        print(
            f"{idx}. {comp.company_name} ({comp.company_name_status})\n"
            f"   Website  : {comp.website} ({comp.website_status})\n"
            f"   Email    : {comp.business_email} ({comp.business_email_status})\n"
            f"   Phone    : {comp.business_phone} ({comp.business_phone_status})\n"
            f"   Address  : {comp.address} ({comp.address_status})\n"
            f"   LinkedIn : {comp.linkedin_url} ({comp.linkedin_url_status})\n"
            f"   Services : {comp.business_services} ({comp.business_services_status})\n"
            f"   Sources  : {', '.join(comp.source_urls) if comp.source_urls else 'Not Found'}\n"
            f"   Date     : {comp.research_date}"
        )

    out_dir = Path(cfg.exports_dir)
    xlsx_path = export_to_excel_file(
        companies,
        out_dir / f"validation_job_{job.job_id}.xlsx",
        job=finished,
    )
    csv_path = export_to_csv_file(
        companies,
        out_dir / f"validation_job_{job.job_id}.csv",
    )

    print("\n--- Validation Complete ---")
    print(f"Job Status        : {finished.status}")
    print(f"Companies Saved   : {finished.researched_count}")
    print(f"API / Web Searches: {finished.api_calls_used} / {finished.web_searches_used}")
    print(f"Est. Cost (USD)   : ${finished.estimated_cost_usd:.4f}")
    print(f"Excel Export      : {xlsx_path}")
    print(f"CSV Export        : {csv_path}")
    return 0 if finished.status == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
