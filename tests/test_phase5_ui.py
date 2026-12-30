"""Phase 5 tests: Verify the Streamlit dashboard loads cleanly without errors."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_cleanly(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AXIT_DB_PATH", str(tmp_path / "ui_test.db"))
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception
    assert any("Axit Research AI V1" in t.value for t in at.title)
