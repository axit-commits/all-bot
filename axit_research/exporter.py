"""CSV and styled Excel (.xlsx) exporters built with Pandas and OpenPyXL."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from axit_research import APP_NAME
from axit_research.config import (
    PARTIALLY_VERIFIED,
    STATUS_NOT_FOUND,
    VERIFIED_WEB_SEARCH,
    VERIFIED_WEBSITE,
)
from axit_research.models import CompanyRecord, ResearchJob, utc_now_iso

EXPORT_COLUMNS = [
    "Company Name",
    "Company Name Status",
    "Business Email",
    "Email Status",
    "Business Phone",
    "Phone Status",
    "Website",
    "Website Status",
    "Address",
    "Address Status",
    "LinkedIn URL",
    "LinkedIn Status",
    "Business Services",
    "Services Status",
    "Source URLs",
    "Evidence Notes",
    "Research Date",
]

_STATUS_COLUMNS = {
    "Company Name Status",
    "Email Status",
    "Phone Status",
    "Website Status",
    "Address Status",
    "LinkedIn Status",
    "Services Status",
}

_STATUS_FILLS = {
    VERIFIED_WEBSITE: PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid"),
    VERIFIED_WEB_SEARCH: PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid"),
    PARTIALLY_VERIFIED: PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
    STATUS_NOT_FOUND: PatternFill(start_color="F3F4F6", end_color="F3F4F6", fill_type="solid"),
}


def companies_to_dataframe(companies: list[CompanyRecord]) -> pd.DataFrame:
    """Convert a list of CompanyRecord objects into a clean Pandas DataFrame."""
    rows = [c.to_export_dict() for c in companies]
    if not rows:
        return pd.DataFrame(columns=EXPORT_COLUMNS)
    return pd.DataFrame(rows, columns=EXPORT_COLUMNS)


def export_to_csv_bytes(companies: list[CompanyRecord]) -> bytes:
    """Serialize researched companies to UTF-8 CSV bytes (Excel-friendly BOM)."""
    df = companies_to_dataframe(companies)
    return df.to_csv(index=False).encode("utf-8-sig")


def export_to_csv_file(companies: list[CompanyRecord], filepath: str | Path) -> Path:
    """Write researched companies to a CSV file on disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(export_to_csv_bytes(companies))
    return path


def export_to_excel_bytes(
    companies: list[CompanyRecord],
    job: ResearchJob | None = None,
) -> bytes:
    """Build a formatted multi-sheet Excel workbook (.xlsx) in memory using OpenPyXL."""
    df = companies_to_dataframe(companies)
    wb = Workbook()

    # Sheet 1: Companies table
    ws = wb.active
    ws.title = "Companies"

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    body_font = Font(size=10, color="111827")

    # Write header row
    for col_idx, col_name in enumerate(EXPORT_COLUMNS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 26

    # Write data rows with status highlighting
    for row_idx, row_dict in enumerate(df.to_dict(orient="records"), start=2):
        for col_idx, col_name in enumerate(EXPORT_COLUMNS, start=1):
            value = str(row_dict.get(col_name, ""))
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = body_font
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if col_name in _STATUS_COLUMNS and value in _STATUS_FILLS:
                cell.fill = _STATUS_FILLS[value]
        ws.row_dimensions[row_idx].height = 24

    # Freeze top header & enable AutoFilter
    ws.freeze_panes = "A2"
    last_col_letter = get_column_letter(len(EXPORT_COLUMNS))
    last_row = max(1, len(df) + 1)
    ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"

    # Set clean, readable column widths
    preferred_widths = {
        "Company Name": 28,
        "Business Email": 28,
        "Business Phone": 20,
        "Website": 30,
        "Address": 36,
        "LinkedIn URL": 36,
        "Business Services": 42,
        "Source URLs": 44,
        "Evidence Notes": 38,
        "Research Date": 15,
    }
    for col_idx, col_name in enumerate(EXPORT_COLUMNS, start=1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = preferred_widths.get(col_name, 20)

    # Sheet 2: Research Summary & Audit Metadata
    summary_ws = wb.create_sheet(title="Research Summary")
    summary_rows = [
        ("Tool", APP_NAME),
        ("Export Timestamp (UTC)", utc_now_iso()),
        ("Total Companies Exported", len(companies)),
    ]
    if job is not None:
        summary_rows.extend(
            [
                ("Job ID", job.job_id),
                ("Business Category", job.category),
                ("Location", job.location),
                ("Requested Companies", job.requested_count),
                ("Job Status", job.status),
                ("Candidates Discovered", job.discovered_count),
                ("Companies Researched", job.researched_count),
                ("Duplicates Skipped", job.duplicates_skipped),
                ("Claude API Calls Used", job.api_calls_used),
                ("Web Searches Used", job.web_searches_used),
                ("Input Tokens Used", job.input_tokens_used),
                ("Output Tokens Used", job.output_tokens_used),
                ("Estimated Cost (USD)", f"${job.estimated_cost_usd:.4f}"),
                ("Job Created At (UTC)", job.created_at),
                ("Job Completed At (UTC)", job.completed_at or "In Progress"),
            ]
        )
    summary_rows.append(
        (
            "Data Policy",
            "Public business contact data only. Missing fields are marked 'Not Found'. "
            "No outreach messages were sent.",
        )
    )

    for r_idx, (label, val) in enumerate(summary_rows, start=1):
        c1 = summary_ws.cell(row=r_idx, column=1, value=label)
        c2 = summary_ws.cell(row=r_idx, column=2, value=val)
        c1.font = Font(bold=True, size=10)
        c2.font = Font(size=10)
    summary_ws.column_dimensions["A"].width = 28
    summary_ws.column_dimensions["B"].width = 68

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def export_to_excel_file(
    companies: list[CompanyRecord],
    filepath: str | Path,
    job: ResearchJob | None = None,
) -> Path:
    """Write a formatted Excel workbook (.xlsx) to disk."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(export_to_excel_bytes(companies, job=job))
    return path
