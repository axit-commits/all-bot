"""Research orchestrator managing the end-to-end lifecycle of each research job.

Coordinates:
- Autonomous company discovery via Claude web search
- Duplicate company detection (within a job or across all research history)
- Ethical public website scraping via BeautifulSoup
- Structured extraction & field-level verification via Claude
- Live step-by-step execution logging to SQLite
- Clean Stop, Pause, and Resume from persistent SQLite checkpoints
"""

from __future__ import annotations

import threading
from typing import Callable

from axit_research.claude_researcher import (
    ApiUsageDelta,
    BudgetExceededError,
    BudgetState,
    ClaudeResearchEngine,
)
from axit_research.config import NOT_FOUND, ResearchConfig
from axit_research.database import ResearchDatabase
from axit_research.gemini_researcher import GeminiFreeResearchEngine
from axit_research.models import ResearchJob
from axit_research.scraper import PublicWebsiteScraper, WebsiteResearchResult


class _JobSignal:
    """Thread-safe pause/stop flags for a single running research job."""

    def __init__(self) -> None:
        self.pause_requested = threading.Event()
        self.stop_requested = threading.Event()


class ResearchOrchestrator:
    """Runs and controls Axit Research AI V1 jobs safely in the background or synchronously."""

    def __init__(
        self,
        db: ResearchDatabase,
        config: ResearchConfig | None = None,
        scraper: PublicWebsiteScraper | None = None,
        engine_factory: Callable[[], ClaudeResearchEngine | GeminiFreeResearchEngine] | None = None,
    ) -> None:
        self.db = db
        self.config = config or ResearchConfig()
        self.scraper = scraper or PublicWebsiteScraper(config=self.config)
        self._engine_factory = engine_factory or self._default_engine_factory
        self._lock = threading.Lock()
        self._signals: dict[int, _JobSignal] = {}
        self._threads: dict[int, threading.Thread] = {}

    def _default_engine_factory(self) -> ClaudeResearchEngine | GeminiFreeResearchEngine:
        provider = self.config.resolved_provider()
        if provider == "gemini":
            return GeminiFreeResearchEngine(config=self.config)
        return ClaudeResearchEngine(config=self.config)

    # ------------------------------------------------------------------
    # Lifecycle Controls: Start, Pause, Resume, Stop
    # ------------------------------------------------------------------

    def is_job_active(self, job_id: int) -> bool:
        """Return True if a background worker thread is currently executing this job."""
        with self._lock:
            thread = self._threads.get(job_id)
            return thread is not None and thread.is_alive()

    def create_and_start_job(
        self,
        category: str,
        location: str,
        requested_count: int,
        *,
        dedupe_globally: bool = True,
    ) -> ResearchJob:
        """Create a new job in SQLite and launch its background research thread."""
        clamped_count = max(1, min(int(requested_count), self.config.max_companies_per_job))
        job = self.db.create_job(
            category=category,
            location=location,
            requested_count=clamped_count,
        )
        assert job.job_id is not None
        self.start_job_async(job.job_id, dedupe_globally=dedupe_globally)
        return job

    def start_job_async(self, job_id: int, *, dedupe_globally: bool = True) -> bool:
        """Start (or resume) a research job in a background daemon thread."""
        with self._lock:
            existing = self._threads.get(job_id)
            if existing is not None and existing.is_alive():
                return False

            signal = _JobSignal()
            self._signals[job_id] = signal
            thread = threading.Thread(
                target=self.run_job,
                args=(job_id,),
                kwargs={"dedupe_globally": dedupe_globally, "signal": signal},
                name=f"axit-research-job-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = thread
            thread.start()
            return True

    def resume_job_async(self, job_id: int, *, dedupe_globally: bool = True) -> bool:
        """Resume a paused or incomplete job from its saved SQLite checkpoint."""
        job = self.db.get_job(job_id)
        if job is None:
            return False
        if job.status not in {"paused", "pending", "failed", "stopped"}:
            return False
        self.db.add_log(
            job_id,
            "Resume requested by user. Picking up from saved checkpoint.",
            level="INFO",
            step="control",
        )
        return self.start_job_async(job_id, dedupe_globally=dedupe_globally)

    def pause_job(self, job_id: int) -> bool:
        """Request a running job to pause cleanly after its current step."""
        with self._lock:
            signal = self._signals.get(job_id)
        if signal is not None:
            signal.pause_requested.set()
            self.db.add_log(
                job_id,
                "Pause requested by user. Waiting for current step to finish cleanly...",
                level="INFO",
                step="control",
            )
            return True

        job = self.db.get_job(job_id)
        if job and job.status == "running":
            self.db.update_job_status(job_id, "paused")
            return True
        return False

    def stop_job(self, job_id: int) -> bool:
        """Request a running or paused job to stop immediately after its current step."""
        with self._lock:
            signal = self._signals.get(job_id)
        if signal is not None:
            signal.stop_requested.set()
            self.db.add_log(
                job_id,
                "Stop requested by user. Halting research cleanly...",
                level="WARNING",
                step="control",
            )
            return True

        job = self.db.get_job(job_id)
        if job and job.status in {"running", "paused", "pending"}:
            self.db.update_job_status(job_id, "stopped")
            self.db.add_log(job_id, "Job marked as stopped.", level="WARNING", step="control")
            return True
        return False

    # ------------------------------------------------------------------
    # Core Research Execution Loop (usable synchronously or in a thread)
    # ------------------------------------------------------------------

    def _record_usage(self, job_id: int, delta: ApiUsageDelta) -> None:
        self.db.increment_job_metrics(
            job_id,
            api_calls_delta=delta.api_calls,
            web_searches_delta=delta.web_searches,
            input_tokens_delta=delta.input_tokens,
            output_tokens_delta=delta.output_tokens,
            cost_usd_delta=delta.estimated_cost_usd,
        )

    def _check_control(self, job_id: int, signal: _JobSignal) -> str | None:
        """Return 'stopped' or 'paused' if user requested interruption, else None."""
        if signal.stop_requested.is_set():
            self.db.update_job_status(job_id, "stopped")
            self.db.add_log(
                job_id,
                "Research stopped cleanly by user.",
                level="WARNING",
                step="control",
            )
            return "stopped"
        if signal.pause_requested.is_set():
            self.db.update_job_status(job_id, "paused")
            self.db.add_log(
                job_id,
                "Research paused cleanly. Progress is saved and can be resumed anytime.",
                level="INFO",
                step="control",
            )
            return "paused"
        return None

    def run_job(
        self,
        job_id: int,
        *,
        dedupe_globally: bool = True,
        signal: _JobSignal | None = None,
    ) -> ResearchJob:
        """Execute a full or resumed research job with strict safety guardrails."""
        active_signal = signal or _JobSignal()
        job = self.db.get_job(job_id)
        if job is None:
            raise ValueError(f"Research job #{job_id} does not exist.")

        self.db.update_job_status(job_id, "running", error_message="")
        self.db.add_log(
            job_id,
            f"Starting research: category='{job.category}', location='{job.location}', "
            f"target={job.requested_count} companies.",
            level="INFO",
            step="start",
        )

        # Hydrate budget state from SQLite so resumed jobs still obey cumulative limits
        budget = BudgetState(
            api_calls_used=job.api_calls_used,
            web_searches_used=job.web_searches_used,
            input_tokens_used=job.input_tokens_used,
            output_tokens_used=job.output_tokens_used,
            estimated_cost_usd=job.estimated_cost_usd,
        )

        try:
            engine = self._engine_factory()

            # Stage 1: Discover companies only if we don't already have candidates saved
            all_candidates = self.db.get_all_candidates(job_id)
            if not all_candidates:
                if self._check_control(job_id, active_signal):
                    return self.db.get_job(job_id)  # type: ignore[return-value]

                self.db.add_log(
                    job_id,
                    "Stage 1/2: Discovering real companies via Claude web search...",
                    level="INFO",
                    step="discovery",
                )

                # Ask Claude to avoid companies already saved in history when deduping globally
                exclude_names: list[str] = []
                exclude_domains: list[str] = []
                if dedupe_globally:
                    known = self.db.get_all_companies(limit=100)
                    exclude_names = [c.company_name for c in known]
                    exclude_domains = [
                        c.normalized_domain for c in known if c.normalized_domain
                    ]

                discovered, delta = engine.discover_companies(
                    category=job.category,
                    location=job.location,
                    count=job.requested_count,
                    budget=budget,
                    exclude_names=exclude_names,
                    exclude_domains=exclude_domains,
                )
                self._record_usage(job_id, delta)

                queued = self.db.add_candidates(job_id, discovered)
                self.db.increment_job_metrics(job_id, discovered_delta=len(queued))
                self.db.add_log(
                    job_id,
                    f"Discovered {len(queued)} unique real candidate companies "
                    f"(used {delta.web_searches} web searches, est. ${delta.estimated_cost_usd:.4f}).",
                    level="INFO",
                    step="discovery",
                )

                if not queued:
                    self.db.update_job_status(job_id, "completed")
                    self.db.add_log(
                        job_id,
                        "No verifiable companies found for this query. Try broadening the category or location.",
                        level="WARNING",
                        step="complete",
                    )
                    return self.db.get_job(job_id)  # type: ignore[return-value]
            else:
                pending_count = len(self.db.get_pending_candidates(job_id))
                self.db.add_log(
                    job_id,
                    f"Loaded {len(all_candidates)} saved candidates ({pending_count} remaining to research).",
                    level="INFO",
                    step="resume",
                )

            # Stage 2: Research each pending candidate one by one
            pending = self.db.get_pending_candidates(job_id)
            for idx, cand in enumerate(pending, start=1):
                if self._check_control(job_id, active_signal):
                    return self.db.get_job(job_id)  # type: ignore[return-value]

                assert cand.candidate_id is not None

                # Duplicate check BEFORE spending any scraping or API budget
                dup = self.db.find_duplicate_company(
                    cand.company_name,
                    cand.website,
                    job_id=None if dedupe_globally else job_id,
                )
                if dup is not None:
                    self.db.update_candidate_status(cand.candidate_id, "skipped_duplicate")
                    self.db.increment_job_metrics(job_id, duplicates_delta=1)
                    self.db.add_log(
                        job_id,
                        f"[{idx}/{len(pending)}] Skipped duplicate: '{cand.company_name}' "
                        f"(matches existing record '{dup.company_name}').",
                        level="WARNING",
                        step="deduplication",
                    )
                    continue

                self.db.update_candidate_status(cand.candidate_id, "in_progress")
                self.db.add_log(
                    job_id,
                    f"[{idx}/{len(pending)}] Scraping public website for '{cand.company_name}' "
                    f"({cand.website})...",
                    level="INFO",
                    step="scraping",
                )

                # Step 2a: Ethical public website scrape
                if cand.website and cand.website != NOT_FOUND:
                    scrape_result = self.scraper.research_website(cand.website)
                else:
                    scrape_result = WebsiteResearchResult(
                        base_url=NOT_FOUND,
                        errors=["No website URL found during discovery"],
                    )

                if scrape_result.succeeded:
                    self.db.add_log(
                        job_id,
                        f"Scraped {len(scrape_result.pages_visited)} public page(s) for '{cand.company_name}' "
                        f"(emails: {len(scrape_result.emails)}, phones: {len(scrape_result.phones)}, "
                        f"LinkedIn: {len(scrape_result.linkedin_urls)}).",
                        level="INFO",
                        step="scraping",
                    )
                else:
                    reason = "; ".join(scrape_result.errors) or "No public pages accessible"
                    self.db.add_log(
                        job_id,
                        f"Public site scrape limited for '{cand.company_name}': {reason}. "
                        "Falling back strictly to public web search verification.",
                        level="WARNING",
                        step="scraping",
                    )

                if self._check_control(job_id, active_signal):
                    # Leave candidate queued so resume processes it next time
                    self.db.update_candidate_status(cand.candidate_id, "queued")
                    return self.db.get_job(job_id)  # type: ignore[return-value]

                # Step 2b: Claude extraction + field-level verification
                self.db.add_log(
                    job_id,
                    f"Verifying & extracting structured details for '{cand.company_name}' via Claude...",
                    level="INFO",
                    step="verification",
                )
                record, delta = engine.extract_and_verify_company(
                    candidate=cand,
                    category=job.category,
                    location=job.location,
                    website_result=scrape_result,
                    budget=budget,
                )
                self._record_usage(job_id, delta)

                # Save with final duplicate check (handles redirected domains)
                saved, was_inserted = self.db.save_company(
                    job_id,
                    record,
                    dedupe_globally=dedupe_globally,
                )
                if was_inserted:
                    self.db.update_candidate_status(cand.candidate_id, "completed")
                    self.db.increment_job_metrics(job_id, researched_delta=1)
                    self.db.add_log(
                        job_id,
                        f"Saved '{saved.company_name}' | Email: {saved.business_email} ({saved.business_email_status}) | "
                        f"Phone: {saved.business_phone} ({saved.business_phone_status}) | "
                        f"Sources: {len(saved.source_urls)} | Est. step cost: ${delta.estimated_cost_usd:.4f}",
                        level="INFO",
                        step="saved",
                    )
                else:
                    self.db.update_candidate_status(cand.candidate_id, "skipped_duplicate")
                    self.db.increment_job_metrics(job_id, duplicates_delta=1)
                    self.db.add_log(
                        job_id,
                        f"Skipped post-extraction duplicate '{record.company_name}' "
                        f"(matched existing '{saved.company_name}').",
                        level="WARNING",
                        step="deduplication",
                    )

            self.db.update_job_status(job_id, "completed")
            final_job = self.db.get_job(job_id)
            assert final_job is not None
            self.db.add_log(
                job_id,
                f"Research completed! Saved {final_job.researched_count} companies, "
                f"skipped {final_job.duplicates_skipped} duplicates. "
                f"Total API calls: {final_job.api_calls_used}, web searches: {final_job.web_searches_used}, "
                f"est. cost: ${final_job.estimated_cost_usd:.4f}.",
                level="INFO",
                step="complete",
            )
            return final_job

        except BudgetExceededError as exc:
            self.db.update_job_status(job_id, "paused", error_message=str(exc))
            self.db.add_log(
                job_id,
                f"Cost/request safety limit reached — job paused automatically: {exc}",
                level="WARNING",
                step="budget",
            )
            return self.db.get_job(job_id)  # type: ignore[return-value]

        except Exception as exc:
            self.db.update_job_status(job_id, "failed", error_message=str(exc))
            self.db.add_log(
                job_id,
                f"Research failed with error: {type(exc).__name__}: {exc}",
                level="ERROR",
                step="error",
            )
            return self.db.get_job(job_id)  # type: ignore[return-value]

        finally:
            with self._lock:
                self._signals.pop(job_id, None)
                self._threads.pop(job_id, None)
