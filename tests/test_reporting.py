"""Tests for TXT and JSON report generation."""

from __future__ import annotations

import json

from ml.inference import CardioVisionPredictor
from ml.reporting import generate_json_report, generate_text_report
from tests.test_ml_pipeline import HIGH_RISK_SAMPLE


def test_text_and_json_reports_contain_required_fields() -> None:
    predictor = CardioVisionPredictor()
    result = predictor.predict(HIGH_RISK_SAMPLE, include_explanation=True)

    txt = generate_text_report(result)
    assert "CARDIOVISION AI" in txt
    assert result["generated_at_utc"] in txt
    assert f"v{result['model_version']}" in txt
    assert result["model_name"] in txt
    assert "uncalibrated model probability" in txt
    assert "DISCLAIMER" in txt
    assert "Chest Pain Type" in txt
    assert "TOP MODEL FEATURE CONTRIBUTIONS" in txt

    raw_json = generate_json_report(result)
    parsed = json.loads(raw_json)
    assert parsed["model_version"] == result["model_version"]
    assert parsed["disease_probability_pct"] == result["disease_probability_pct"]
    assert parsed["probability_is_clinically_calibrated"] is False
    assert "disclaimer" in parsed
