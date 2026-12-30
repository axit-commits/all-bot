"""Axit Research AI V1 — Streamlit Dashboard.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from axit_research import APP_NAME, __version__
from axit_research.config import (
    PARTIALLY_VERIFIED,
    STATUS_NOT_FOUND,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
    ResearchConfig,
    has_anthropic_api_key,
    has_gemini_api_key,
)
from axit_research.database import ResearchDatabase
from axit_research.exporter import (
    companies_to_dataframe,
    export_to_csv_bytes,
    export_to_excel_bytes,
)
from axit_research.models import ResearchJob
from axit_research.orchestrator import ResearchOrchestrator

# ----------------------------------------------------------------------
# Page Config & Secret Bridge (env vars first, optional Streamlit secrets)
# ----------------------------------------------------------------------

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_optional_streamlit_secrets() -> None:
    """Allow GitHub/Streamlit secret injection without ever hardcoding keys."""
    for env_name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "VERTEX_API_KEY"):
        if not os.getenv(env_name):
            try:
                secret_val = st.secrets.get(env_name, "")
                if secret_val:
                    os.environ[env_name] = str(secret_val).strip()
            except Exception:
                pass


_sync_optional_streamlit_secrets()


@st.cache_resource
def get_database() -> ResearchDatabase:
    """Single shared SQLite database connection manager."""
    cfg = ResearchConfig()
    return ResearchDatabase(cfg.db_path)


@st.cache_resource
def get_orchestrator() -> ResearchOrchestrator:
    """Single shared orchestrator so background threads persist across UI reruns."""
    cfg = ResearchConfig()
    return ResearchOrchestrator(db=get_database(), config=cfg)


def _style_status_cell(val: object) -> str:
    text = str(val)
    if text == VERIFIED_WEBSITE:
        return "background-color: #d1fae5; color: #065f46; font-weight: 600;"
    if text == VERIFIED_WEB_SEARCH:
        return "background-color: #dbeafe; color: #1e40af; font-weight: 600;"
    if text == PARTIALLY_VERIFIED:
        return "background-color: #fef3c7; color: #92400e; font-weight: 600;"
    if text == STATUS_NOT_FOUND:
        return "background-color: #f3f4f6; color: #4b5563;"
    return ""


def _render_companies_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No companies saved for this view yet.")
        return

    status_cols = [c for c in df.columns if c.endswith("Status")]
    styled = df.style.map(_style_status_cell, subset=status_cols)
    st.dataframe(styled, width="stretch", hide_index=True)


def _render_export_buttons(
    df_companies: list,
    prefix: str,
    job: ResearchJob | None = None,
) -> None:
    if not df_companies:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Download Excel (.xlsx)",
            data=export_to_excel_bytes(df_companies, job=job),
            file_name=f"{prefix}_{stamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
            key=f"dl_xlsx_{prefix}_{job.job_id if job else 'all'}",
        )
    with col2:
        st.download_button(
            label="📄 Download CSV (.csv)",
            data=export_to_csv_bytes(df_companies),
            file_name=f"{prefix}_{stamp}.csv",
            mime="text/csv",
            width="stretch",
            key=f"dl_csv_{prefix}_{job.job_id if job else 'all'}",
        )


def _render_logs_console(db: ResearchDatabase, job_id: int) -> None:
    logs = db.get_logs_for_job(job_id, limit=300)
    if not logs:
        st.caption("No logs recorded yet.")
        return
    lines = [
        f"[{entry.created_at}] [{entry.level:<7}] [{entry.step:<13}] {entry.message}"
        for entry in logs
    ]
    st.code("\n".join(lines), language="text")


# ----------------------------------------------------------------------
# Sidebar: Provider Selector, API Key Status, Cost Controls, & Rules
# ----------------------------------------------------------------------

db = get_database()
orch = get_orchestrator()
default_cfg = ResearchConfig()

with st.sidebar:
    st.title(f"🔎 {APP_NAME}")
    st.caption(f"Version {__version__} • Local SQLite + AI Web Research")
    st.divider()

    st.subheader("🤖 AI Research Engine")
    provider_labels = {
        "gemini": "Gemini + Free Web Search (Free Tier Friendly)",
        "claude": "Claude API + Built-in Web Search",
    }
    default_provider_idx = 0 if default_cfg.resolved_provider() == "gemini" else 1
    selected_provider = st.selectbox(
        "Research Provider",
        options=["gemini", "claude"],
        index=default_provider_idx,
        format_func=lambda key: provider_labels[key],
    )

    if selected_provider == "gemini":
        selected_gemini_model = st.selectbox(
            "Gemini Model",
            options=["gemini-2.5-flash", "gemini-2.5-flash-lite"],
            index=0,
            help="Works with Google AI Studio Free Tier keys or Vertex Express keys.",
        )
        selected_claude_model = default_cfg.claude_model
        api_ready = has_gemini_api_key()
        if api_ready:
            st.success("GEMINI_API_KEY detected in environment.")
        else:
            st.error("GEMINI_API_KEY not found.")
            st.markdown(
                "Set `GEMINI_API_KEY` (free tier at aistudio.google.com/app/api-keys) "
                "in your environment or local `.env` file."
            )
    else:
        selected_claude_model = st.selectbox(
            "Claude Model",
            options=[
                "claude-sonnet-4-5-20250929",
                "claude-haiku-4-5-20251001",
            ],
            index=0,
            help="Sonnet offers higher extraction accuracy; Haiku reduces token cost.",
        )
        selected_gemini_model = default_cfg.gemini_model
        api_ready = has_anthropic_api_key()
        if api_ready:
            st.success("ANTHROPIC_API_KEY detected in environment.")
        else:
            st.error("ANTHROPIC_API_KEY not found.")
            st.markdown(
                "Set `ANTHROPIC_API_KEY` in your environment or local `.env` file "
                "(see `.env.example`)."
            )

    st.divider()
    st.subheader("🛡️ Request & Cost Controls")
    max_api_calls = st.slider(
        "Max API Calls / Job",
        min_value=5,
        max_value=80,
        value=default_cfg.max_api_calls_per_job,
    )
    max_web_searches = st.slider(
        "Max Web Searches / Job",
        min_value=5,
        max_value=60,
        value=default_cfg.max_web_searches_per_job,
    )
    max_cost_usd = st.number_input(
        "Max Estimated Cost / Job (USD)",
        min_value=0.10,
        max_value=20.00,
        value=float(default_cfg.max_cost_usd_per_job),
        step=0.25,
    )
    request_delay = st.slider(
        "Website Rate-Limit Delay (sec)",
        min_value=0.5,
        max_value=5.0,
        value=float(default_cfg.request_delay_seconds),
        step=0.5,
    )
    dedupe_globally = st.checkbox(
        "Skip duplicates across all past jobs",
        value=True,
        help="When enabled, companies already stored in SQLite are skipped automatically.",
    )

    active_config = ResearchConfig(
        db_path=default_cfg.db_path,
        exports_dir=default_cfg.exports_dir,
        provider=selected_provider,
        claude_model=selected_claude_model,
        gemini_model=selected_gemini_model,
        max_companies_per_job=default_cfg.max_companies_per_job,
        request_delay_seconds=float(request_delay),
        max_pages_per_company=default_cfg.max_pages_per_company,
        max_api_calls_per_job=int(max_api_calls),
        max_web_searches_per_job=int(max_web_searches),
        max_cost_usd_per_job=float(max_cost_usd),
    )
    orch.config = active_config
    orch.scraper.config = active_config

    st.divider()
    st.subheader("📜 Strict Research Rules")
    st.markdown(
        """
        - Never fabricate company information
        - Public business contact data only
        - Respects `robots.txt` & HTTP 403/429
        - Missing fields marked **Not Found**
        - Stores evidence URLs & research dates
        - No automated outreach messages
        """
    )


# ----------------------------------------------------------------------
# Main Tabs
# ----------------------------------------------------------------------

st.title(f"🔎 {APP_NAME}")
st.markdown(
    "Autonomous, fact-checked company discovery and public website research "
    "powered by **Gemini / Claude AI**, **BeautifulSoup**, and **SQLite**."
)

if "active_job_id" not in st.session_state:
    recent_jobs = db.list_jobs(limit=1)
    st.session_state.active_job_id = recent_jobs[0].job_id if recent_jobs else None

tab_live, tab_history, tab_all = st.tabs(
    ["🚀 New & Live Research", "🕒 Research History", "🏢 All Companies"]
)


# ----------------------------------------------------------------------
# Tab 1: New Research & Live Progress Monitor
# ----------------------------------------------------------------------

with tab_live:
    st.subheader("Start a New Research Job")
    with st.form("new_research_form", clear_on_submit=False):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            category = st.text_input(
                "Business Category / Industry",
                placeholder="e.g., Solar Energy Companies, Dental Clinics, SaaS Startups",
            )
        with c2:
            location = st.text_input(
                "Location",
                placeholder="e.g., Pune, India or Austin, Texas",
            )
        with c3:
            requested_count = st.number_input(
                "Number of Companies",
                min_value=1,
                max_value=active_config.max_companies_per_job,
                value=5,
                step=1,
                help="Start with 5 companies to validate research quality and cost first.",
            )

        submitted = st.form_submit_button(
            "▶️ Start Autonomous Research",
            type="primary",
            disabled=not api_ready,
            width="stretch",
        )

    if submitted:
        if not category.strip() or not location.strip():
            st.warning("Please enter both a Business Category and a Location.")
        else:
            new_job = orch.create_and_start_job(
                category=category.strip(),
                location=location.strip(),
                requested_count=int(requested_count),
                dedupe_globally=dedupe_globally,
            )
            st.session_state.active_job_id = new_job.job_id
            st.toast(f"Started Job #{new_job.job_id} for {category} in {location}")
            st.rerun()

    st.divider()

    active_job_id = st.session_state.get("active_job_id")
    if active_job_id is None:
        st.info(
            "Enter a business category, location, and company count (start with 5) "
            "above to launch your first research job."
        )
    else:

        @st.fragment(run_every="2s")
        def render_live_job_monitor(job_id: int) -> None:
            job = db.get_job(job_id)
            if job is None:
                st.warning(f"Job #{job_id} not found.")
                return

            is_active = orch.is_job_active(job_id)
            effective_status = "running" if is_active else job.status

            h1, h2 = st.columns([3, 2])
            with h1:
                st.subheader(
                    f"Job #{job.job_id}: {job.category} — {job.location}"
                )
                status_icons = {
                    "running": "🟢 RUNNING",
                    "paused": "🟡 PAUSED",
                    "stopped": "🔴 STOPPED",
                    "completed": "✅ COMPLETED",
                    "failed": "❌ FAILED",
                    "pending": "⏳ PENDING",
                }
                st.caption(
                    f"Status: **{status_icons.get(effective_status, effective_status.upper())}** "
                    f"• Target: {job.requested_count} companies • Created: {job.created_at}"
                )

            with h2:
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button(
                        "⏸️ Pause",
                        disabled=not is_active,
                        width="stretch",
                        key=f"btn_pause_{job_id}",
                    ):
                        orch.pause_job(job_id)
                        st.toast("Pause requested...")
                with b2:
                    can_resume = (
                        not is_active
                        and api_ready
                        and job.status in {"paused", "stopped", "failed", "pending"}
                    )
                    if st.button(
                        "▶️ Resume",
                        disabled=not can_resume,
                        width="stretch",
                        key=f"btn_resume_{job_id}",
                    ):
                        orch.resume_job_async(job_id, dedupe_globally=dedupe_globally)
                        st.toast(f"Resuming Job #{job_id}...")
                        st.rerun()
                with b3:
                    can_stop = is_active or job.status in {"paused", "pending"}
                    if st.button(
                        "⏹️ Stop",
                        disabled=not can_stop,
                        width="stretch",
                        key=f"btn_stop_{job_id}",
                    ):
                        orch.stop_job(job_id)
                        st.toast("Stop requested...")

            if job.error_message:
                st.warning(f"Notice: {job.error_message}")

            total_target = max(job.discovered_count or job.requested_count, 1)
            processed = job.researched_count + job.duplicates_skipped
            progress_ratio = min(1.0, processed / total_target)
            if job.status == "completed":
                progress_ratio = 1.0
            st.progress(
                progress_ratio,
                text=(
                    f"Processed {processed} / {total_target} "
                    f"(Saved: {job.researched_count}, Duplicates Skipped: {job.duplicates_skipped})"
                ),
            )

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Discovered", job.discovered_count)
            m2.metric("Saved", job.researched_count)
            m3.metric("Duplicates Skipped", job.duplicates_skipped)
            m4.metric("API / Web Searches", f"{job.api_calls_used} / {job.web_searches_used}")
            m5.metric("Est. Cost (USD)", f"${job.estimated_cost_usd:.4f}")

            companies = db.get_companies_for_job(job_id)
            st.markdown("#### Extracted & Verified Companies")
            _render_companies_table(companies_to_dataframe(companies))
            _render_export_buttons(
                companies,
                prefix=f"axit_research_job_{job_id}",
                job=job,
            )

            with st.expander("📋 Live Execution Logs", expanded=True):
                _render_logs_console(db, job_id)

        render_live_job_monitor(active_job_id)


# ----------------------------------------------------------------------
# Tab 2: Research History
# ----------------------------------------------------------------------

with tab_history:
    st.subheader("Research History")
    jobs = db.list_jobs(limit=50)
    if not jobs:
        st.info("No research jobs yet. Start one in the 'New & Live Research' tab.")
    else:
        history_rows = [
            {
                "Job ID": j.job_id,
                "Category": j.category,
                "Location": j.location,
                "Status": j.status.upper(),
                "Requested": j.requested_count,
                "Saved": j.researched_count,
                "Duplicates": j.duplicates_skipped,
                "Searches": j.web_searches_used,
                "Est. Cost ($)": f"${j.estimated_cost_usd:.4f}",
                "Created (UTC)": j.created_at,
            }
            for j in jobs
        ]
        st.dataframe(pd.DataFrame(history_rows), width="stretch", hide_index=True)

        selected_id = st.selectbox(
            "Select a past job to inspect, resume, or export",
            options=[j.job_id for j in jobs if j.job_id is not None],
            format_func=lambda jid: next(
                (
                    f"Job #{j.job_id} — {j.category} ({j.location}) [{j.status.upper()}]"
                    for j in jobs
                    if j.job_id == jid
                ),
                f"Job #{jid}",
            ),
        )
        if selected_id is not None:
            sel_job = db.get_job(selected_id)
            if sel_job:
                hc1, hc2 = st.columns([3, 1])
                with hc1:
                    st.markdown(
                        f"**Selected:** Job #{sel_job.job_id} — `{sel_job.category}` in `{sel_job.location}` "
                        f"({sel_job.status.upper()})"
                    )
                with hc2:
                    if st.button(
                        "🔍 Open in Live Monitor",
                        key=f"open_live_{selected_id}",
                        width="stretch",
                    ):
                        st.session_state.active_job_id = selected_id
                        st.toast(f"Loaded Job #{selected_id} in Live Research tab.")
                        st.rerun()

                sel_companies = db.get_companies_for_job(selected_id)
                _render_companies_table(companies_to_dataframe(sel_companies))
                _render_export_buttons(
                    sel_companies,
                    prefix=f"axit_research_job_{selected_id}",
                    job=sel_job,
                )
                with st.expander("📋 Execution Logs for Selected Job", expanded=False):
                    _render_logs_console(db, selected_id)


# ----------------------------------------------------------------------
# Tab 3: All Companies (Database Explorer)
# ----------------------------------------------------------------------

with tab_all:
    st.subheader("All Researched Companies (SQLite)")
    all_companies = db.get_all_companies(limit=500)
    if not all_companies:
        st.info("Your local SQLite company database is currently empty.")
    else:
        search_term = st.text_input(
            "Filter companies by name, email, website, address, or services",
            placeholder="Type to filter...",
        ).strip().lower()

        filtered = all_companies
        if search_term:
            filtered = [
                c
                for c in all_companies
                if search_term in c.company_name.lower()
                or search_term in c.business_email.lower()
                or search_term in c.website.lower()
                or search_term in c.address.lower()
                or search_term in c.business_services.lower()
            ]

        st.caption(f"Showing {len(filtered)} of {len(all_companies)} stored companies.")
        _render_companies_table(companies_to_dataframe(filtered))
        _render_export_buttons(filtered, prefix="axit_research_all_companies", job=None)
