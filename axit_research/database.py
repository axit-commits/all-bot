"""SQLite persistence layer for Axit Research AI V1.

Stores:
1. research_jobs      — history, status, progress counters, and API cost tracking
2. job_candidates     — checkpoint queue so jobs can be paused and resumed safely
3. companies          — researched companies, verification statuses, and evidence URLs
4. research_logs      — live execution logs for every research job
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from axit_research.config import NOT_FOUND, STATUS_NOT_FOUND
from axit_research.models import (
    CompanyCandidate,
    CompanyRecord,
    ResearchJob,
    ResearchLogEntry,
    normalize_company_name,
    normalize_domain,
    utc_now_iso,
)


class ResearchDatabase:
    """Thread-safe SQLite wrapper for storing research jobs, companies, and logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection with row access by column name and foreign keys."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create database tables and indexes if they do not exist yet."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    location TEXT NOT NULL,
                    requested_count INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    discovered_count INTEGER NOT NULL DEFAULT 0,
                    researched_count INTEGER NOT NULL DEFAULT 0,
                    duplicates_skipped INTEGER NOT NULL DEFAULT 0,
                    api_calls_used INTEGER NOT NULL DEFAULT 0,
                    web_searches_used INTEGER NOT NULL DEFAULT 0,
                    input_tokens_used INTEGER NOT NULL DEFAULT 0,
                    output_tokens_used INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS job_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    company_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    website TEXT NOT NULL DEFAULT 'Not Found',
                    normalized_domain TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT 'Not Found',
                    discovery_notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'queued',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES research_jobs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS companies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    company_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    business_email TEXT NOT NULL DEFAULT 'Not Found',
                    business_phone TEXT NOT NULL DEFAULT 'Not Found',
                    website TEXT NOT NULL DEFAULT 'Not Found',
                    normalized_domain TEXT NOT NULL DEFAULT '',
                    address TEXT NOT NULL DEFAULT 'Not Found',
                    linkedin_url TEXT NOT NULL DEFAULT 'Not Found',
                    business_services TEXT NOT NULL DEFAULT 'Not Found',
                    source_urls_json TEXT NOT NULL DEFAULT '[]',
                    company_name_status TEXT NOT NULL DEFAULT 'Not Found',
                    business_email_status TEXT NOT NULL DEFAULT 'Not Found',
                    business_phone_status TEXT NOT NULL DEFAULT 'Not Found',
                    website_status TEXT NOT NULL DEFAULT 'Not Found',
                    address_status TEXT NOT NULL DEFAULT 'Not Found',
                    linkedin_url_status TEXT NOT NULL DEFAULT 'Not Found',
                    business_services_status TEXT NOT NULL DEFAULT 'Not Found',
                    evidence_notes TEXT NOT NULL DEFAULT '',
                    research_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES research_jobs(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS research_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    level TEXT NOT NULL,
                    step TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES research_jobs(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_companies_norm_name
                    ON companies(normalized_name);
                CREATE INDEX IF NOT EXISTS idx_companies_norm_domain
                    ON companies(normalized_domain);
                CREATE INDEX IF NOT EXISTS idx_companies_job_id
                    ON companies(job_id);
                CREATE INDEX IF NOT EXISTS idx_candidates_job_status
                    ON job_candidates(job_id, status);
                CREATE INDEX IF NOT EXISTS idx_logs_job_id
                    ON research_logs(job_id, id);
                """
            )

    # ------------------------------------------------------------------
    # Research Jobs CRUD
    # ------------------------------------------------------------------

    def create_job(
        self,
        category: str,
        location: str,
        requested_count: int,
    ) -> ResearchJob:
        """Create and persist a new research job."""
        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO research_jobs (
                    category, location, requested_count, status,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                (category.strip(), location.strip(), int(requested_count), now, now),
            )
            job_id = int(cursor.lastrowid)
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: int) -> ResearchJob | None:
        """Fetch a single research job by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM research_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[ResearchJob]:
        """List recent research jobs, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM research_jobs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def update_job_status(
        self,
        job_id: int,
        status: str,
        error_message: str | None = None,
    ) -> None:
        """Update job lifecycle status (pending, running, paused, stopped, completed, failed)."""
        now = utc_now_iso()
        completed_at = now if status in {"completed", "stopped", "failed"} else None
        with self._connect() as conn:
            if error_message is not None:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = ?, error_message = ?, updated_at = ?,
                        completed_at = COALESCE(?, completed_at)
                    WHERE id = ?
                    """,
                    (status, error_message, now, completed_at, job_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE research_jobs
                    SET status = ?, updated_at = ?,
                        completed_at = CASE
                            WHEN ? IN ('completed', 'stopped', 'failed') THEN ?
                            WHEN ? = 'running' THEN NULL
                            ELSE completed_at
                        END
                    WHERE id = ?
                    """,
                    (status, now, status, now, status, job_id),
                )

    def increment_job_metrics(
        self,
        job_id: int,
        *,
        discovered_delta: int = 0,
        researched_delta: int = 0,
        duplicates_delta: int = 0,
        api_calls_delta: int = 0,
        web_searches_delta: int = 0,
        input_tokens_delta: int = 0,
        output_tokens_delta: int = 0,
        cost_usd_delta: float = 0.0,
    ) -> None:
        """Atomically increment progress and cost-control counters on a job."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE research_jobs
                SET discovered_count = discovered_count + ?,
                    researched_count = researched_count + ?,
                    duplicates_skipped = duplicates_skipped + ?,
                    api_calls_used = api_calls_used + ?,
                    web_searches_used = web_searches_used + ?,
                    input_tokens_used = input_tokens_used + ?,
                    output_tokens_used = output_tokens_used + ?,
                    estimated_cost_usd = ROUND(estimated_cost_usd + ?, 6),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    discovered_delta,
                    researched_delta,
                    duplicates_delta,
                    api_calls_delta,
                    web_searches_delta,
                    input_tokens_delta,
                    output_tokens_delta,
                    cost_usd_delta,
                    now,
                    job_id,
                ),
            )

    # ------------------------------------------------------------------
    # Candidate Queue (enables Pause & Resume without losing progress)
    # ------------------------------------------------------------------

    def add_candidates(
        self,
        job_id: int,
        candidates: list[CompanyCandidate],
    ) -> list[CompanyCandidate]:
        """Save discovered candidates to the job queue, skipping duplicates in the queue."""
        now = utc_now_iso()
        inserted: list[CompanyCandidate] = []
        with self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT normalized_name, normalized_domain FROM job_candidates WHERE job_id = ?",
                (job_id,),
            ).fetchall()
            seen_names = {r["normalized_name"] for r in existing_rows if r["normalized_name"]}
            seen_domains = {r["normalized_domain"] for r in existing_rows if r["normalized_domain"]}

            for cand in candidates:
                norm_name = normalize_company_name(cand.company_name)
                norm_domain = normalize_domain(cand.website)
                if not norm_name:
                    continue
                if norm_name in seen_names or (norm_domain and norm_domain in seen_domains):
                    continue

                cursor = conn.execute(
                    """
                    INSERT INTO job_candidates (
                        job_id, company_name, normalized_name, website,
                        normalized_domain, source_url, discovery_notes,
                        status, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                    """,
                    (
                        job_id,
                        cand.company_name.strip(),
                        norm_name,
                        (cand.website or NOT_FOUND).strip(),
                        norm_domain,
                        (cand.source_url or NOT_FOUND).strip(),
                        (cand.discovery_notes or "").strip(),
                        now,
                        now,
                    ),
                )
                seen_names.add(norm_name)
                if norm_domain:
                    seen_domains.add(norm_domain)

                inserted.append(
                    CompanyCandidate(
                        candidate_id=int(cursor.lastrowid),
                        job_id=job_id,
                        company_name=cand.company_name.strip(),
                        website=(cand.website or NOT_FOUND).strip(),
                        source_url=(cand.source_url or NOT_FOUND).strip(),
                        discovery_notes=(cand.discovery_notes or "").strip(),
                        status="queued",
                    )
                )
        return inserted

    def get_pending_candidates(self, job_id: int) -> list[CompanyCandidate]:
        """Return candidates still waiting to be researched for a job."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM job_candidates
                WHERE job_id = ? AND status IN ('queued', 'in_progress')
                ORDER BY id ASC
                """,
                (job_id,),
            ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def get_all_candidates(self, job_id: int) -> list[CompanyCandidate]:
        """Return all candidates recorded for a job regardless of status."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM job_candidates WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def update_candidate_status(self, candidate_id: int, status: str) -> None:
        """Update a candidate's processing state (queued, in_progress, completed, skipped_duplicate, failed)."""
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE job_candidates SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, candidate_id),
            )

    # ------------------------------------------------------------------
    # Companies & Duplicate Detection
    # ------------------------------------------------------------------

    def find_duplicate_company(
        self,
        company_name: str,
        website: str = NOT_FOUND,
        *,
        job_id: int | None = None,
    ) -> CompanyRecord | None:
        """Check whether a company already exists by normalized name or website domain.

        If job_id is given, checks only within that job; if job_id is None, checks
        across the entire research database.
        """
        norm_name = normalize_company_name(company_name)
        norm_domain = normalize_domain(website)

        if not norm_name and not norm_domain:
            return None

        conditions: list[str] = []
        params: list[object] = []

        if norm_name:
            conditions.append("normalized_name = ?")
            params.append(norm_name)
        if norm_domain:
            conditions.append("normalized_domain = ?")
            params.append(norm_domain)

        where_clause = f"({' OR '.join(conditions)})"
        if job_id is not None:
            where_clause = f"job_id = ? AND {where_clause}"
            params.insert(0, job_id)

        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM companies WHERE {where_clause} ORDER BY id DESC LIMIT 1",
                tuple(params),
            ).fetchone()
        return self._row_to_company(row) if row else None

    def save_company(
        self,
        job_id: int,
        record: CompanyRecord,
        *,
        allow_duplicate: bool = False,
        dedupe_globally: bool = False,
    ) -> tuple[CompanyRecord, bool]:
        """Insert a researched company record.

        Returns (saved_or_existing_record, was_inserted).
        If a duplicate is detected and allow_duplicate is False, returns the
        existing record and False without inserting a duplicate row.
        """
        if not allow_duplicate:
            existing = self.find_duplicate_company(
                record.company_name,
                record.website,
                job_id=None if dedupe_globally else job_id,
            )
            if existing is not None:
                return existing, False

        now = utc_now_iso()
        sources = record.deduplicated_source_urls()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO companies (
                    job_id, company_name, normalized_name,
                    business_email, business_phone, website, normalized_domain,
                    address, linkedin_url, business_services, source_urls_json,
                    company_name_status, business_email_status,
                    business_phone_status, website_status, address_status,
                    linkedin_url_status, business_services_status,
                    evidence_notes, research_date, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    (record.company_name or NOT_FOUND).strip(),
                    record.normalized_name,
                    (record.business_email or NOT_FOUND).strip(),
                    (record.business_phone or NOT_FOUND).strip(),
                    (record.website or NOT_FOUND).strip(),
                    record.normalized_domain,
                    (record.address or NOT_FOUND).strip(),
                    (record.linkedin_url or NOT_FOUND).strip(),
                    (record.business_services or NOT_FOUND).strip(),
                    json.dumps(sources),
                    record.company_name_status or STATUS_NOT_FOUND,
                    record.business_email_status or STATUS_NOT_FOUND,
                    record.business_phone_status or STATUS_NOT_FOUND,
                    record.website_status or STATUS_NOT_FOUND,
                    record.address_status or STATUS_NOT_FOUND,
                    record.linkedin_url_status or STATUS_NOT_FOUND,
                    record.business_services_status or STATUS_NOT_FOUND,
                    (record.evidence_notes or "").strip(),
                    record.research_date,
                    now,
                ),
            )
            record_id = int(cursor.lastrowid)

        saved = self.get_company(record_id)
        return saved, True  # type: ignore[return-value]

    def get_company(self, record_id: int) -> CompanyRecord | None:
        """Fetch a single company record by primary key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM companies WHERE id = ?",
                (record_id,),
            ).fetchone()
        return self._row_to_company(row) if row else None

    def get_companies_for_job(self, job_id: int) -> list[CompanyRecord]:
        """Return all researched companies belonging to a specific job."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM companies WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
        return [self._row_to_company(r) for r in rows]

    def get_all_companies(self, limit: int = 500) -> list[CompanyRecord]:
        """Return all researched companies across all jobs, newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM companies ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_company(r) for r in rows]

    # ------------------------------------------------------------------
    # Live Execution Logs
    # ------------------------------------------------------------------

    def add_log(
        self,
        job_id: int,
        message: str,
        *,
        level: str = "INFO",
        step: str = "general",
    ) -> ResearchLogEntry:
        """Append a live execution log entry for a research job."""
        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO research_logs (job_id, level, step, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (job_id, level.upper(), step, message, now),
            )
            log_id = int(cursor.lastrowid)
        return ResearchLogEntry(
            log_id=log_id,
            job_id=job_id,
            level=level.upper(),
            step=step,
            message=message,
            created_at=now,
        )

    def get_logs_for_job(
        self,
        job_id: int,
        limit: int = 300,
    ) -> list[ResearchLogEntry]:
        """Return execution logs for a job in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM research_logs
                WHERE job_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (job_id, limit),
            ).fetchall()
        return [
            ResearchLogEntry(
                log_id=int(r["id"]),
                job_id=int(r["job_id"]),
                level=str(r["level"]),
                step=str(r["step"]),
                message=str(r["message"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Row Mappers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> ResearchJob:
        return ResearchJob(
            job_id=int(row["id"]),
            category=str(row["category"]),
            location=str(row["location"]),
            requested_count=int(row["requested_count"]),
            status=str(row["status"]),
            discovered_count=int(row["discovered_count"]),
            researched_count=int(row["researched_count"]),
            duplicates_skipped=int(row["duplicates_skipped"]),
            api_calls_used=int(row["api_calls_used"]),
            web_searches_used=int(row["web_searches_used"]),
            input_tokens_used=int(row["input_tokens_used"]),
            output_tokens_used=int(row["output_tokens_used"]),
            estimated_cost_usd=float(row["estimated_cost_usd"]),
            error_message=str(row["error_message"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> CompanyCandidate:
        return CompanyCandidate(
            candidate_id=int(row["id"]),
            job_id=int(row["job_id"]),
            company_name=str(row["company_name"]),
            website=str(row["website"]),
            source_url=str(row["source_url"]),
            discovery_notes=str(row["discovery_notes"]),
            status=str(row["status"]),
        )

    @staticmethod
    def _row_to_company(row: sqlite3.Row) -> CompanyRecord:
        try:
            source_urls = json.loads(row["source_urls_json"])
            if not isinstance(source_urls, list):
                source_urls = []
        except json.JSONDecodeError:
            source_urls = []

        return CompanyRecord(
            record_id=int(row["id"]),
            job_id=int(row["job_id"]),
            company_name=str(row["company_name"]),
            business_email=str(row["business_email"]),
            business_phone=str(row["business_phone"]),
            website=str(row["website"]),
            address=str(row["address"]),
            linkedin_url=str(row["linkedin_url"]),
            business_services=str(row["business_services"]),
            source_urls=[str(u) for u in source_urls],
            company_name_status=str(row["company_name_status"]),
            business_email_status=str(row["business_email_status"]),
            business_phone_status=str(row["business_phone_status"]),
            website_status=str(row["website_status"]),
            address_status=str(row["address_status"]),
            linkedin_url_status=str(row["linkedin_url_status"]),
            business_services_status=str(row["business_services_status"]),
            evidence_notes=str(row["evidence_notes"]),
            research_date=str(row["research_date"]),
        )
