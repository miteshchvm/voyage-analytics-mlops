"""Smoke test for the Streamlit app using Streamlit's AppTest harness."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py"


def test_streamlit_app_runs_without_exceptions():
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    # Five tabs: flight price, gender, recommender, monitoring, about.
    assert len(at.tabs) == 5
    # Hero + sidebar text rendered.
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Voyage Analytics" in text
    assert "MLOps Control Room" in text
    # Inputs rendered for each interactive tab.
    assert len(at.selectbox) >= 6
    assert len(at.number_input) >= 1
    assert len(at.button) >= 3
    # KPI metrics rendered.
    assert len(at.metric) >= 8


def test_streamlit_app_handles_unknown_place(monkeypatch):
    """Changing the place selectbox should not break the app (place filter path)."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception
    # The place filter's first option is "Any destination"; selecting a real place exercises the filter branch.
    place_select = next(s for s in at.selectbox if s.label == "Restrict to destination")
    place_select.select("Salvador (BH)").run()
    assert not at.exception
    text = " ".join(str(m.value) for m in at.markdown)
    assert "Hotel K" in text

