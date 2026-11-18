"""End-to-end Streamlit UI tests using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_assessment_workflow_and_state_persistence() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception, f"Initial load failed: {at.exception}"
    # No prediction result should appear before clicking Analyze
    assert "assessment_result" not in at.session_state

    # Submit the Heart Risk Assessment form
    assert len(at.button) >= 1
    at.button[0].click().run()
    assert not at.exception, f"Prediction submission failed: {at.exception}"
    assert "assessment_result" in at.session_state
    res = at.session_state["assessment_result"]
    assert res["prediction"] in (0, 1)
    assert 0.0 <= res["disease_probability_pct"] <= 100.0
    assert res["explanation"] is not None

    # Verify session state persists cleanly across reruns
    at.run()
    assert not at.exception
    assert "assessment_result" in at.session_state


def test_streamlit_all_navigation_pages_render_cleanly() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in [
        "Overview",
        "Heart Risk Assessment",
        "Model Performance",
        "Explainable AI",
        "About",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised: {at.exception}"
