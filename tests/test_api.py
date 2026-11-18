"""Tests for the FastAPI backend endpoints and Pydantic validation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app
from tests.test_ml_pipeline import HIGH_RISK_SAMPLE, LOW_RISK_SAMPLE

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "2.0.0"


def test_model_info_endpoint() -> None:
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["champion_model"]
    assert len(body["training_config"]["clinical_features"]) == 13
    assert "id" in body["training_config"]["excluded_leaked_columns"]
    assert len(body["global_shap_importance"]) == 13


def test_model_metrics_endpoint() -> None:
    resp = client.get("/model-metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["models"].keys()) == {
        "Logistic Regression",
        "Random Forest",
        "Support Vector Machine",
        "Gradient Boosting",
    }
    assert body["baseline_audit"]["available"] is True


def test_predict_endpoint_valid_and_missing_optional() -> None:
    resp = client.post("/predict", json={**HIGH_RISK_SAMPLE, "include_explanation": True})
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["disease_probability_pct"] <= 100.0
    assert body["explanation"] is not None
    assert len(body["explanation"]["contributions"]) == 13

    # Minimal required fields only (age, sex, cp) -> remaining imputed by pipeline
    resp_min = client.post(
        "/predict",
        json={"age": 55, "sex": "Male", "cp": "asymptomatic", "include_explanation": False},
    )
    assert resp_min.status_code == 200
    assert resp_min.json()["explanation"] is None


def test_predict_endpoint_rejects_invalid_and_extra_fields() -> None:
    # Out of range age
    resp1 = client.post("/predict", json={**LOW_RISK_SAMPLE, "age": 5})
    assert resp1.status_code == 422

    # Invalid category
    resp2 = client.post("/predict", json={**LOW_RISK_SAMPLE, "cp": "invalid"})
    assert resp2.status_code == 422

    # Extra leaked field rejected (extra="forbid")
    resp3 = client.post("/predict", json={**LOW_RISK_SAMPLE, "id": 1, "dataset": "VA"})
    assert resp3.status_code == 422
