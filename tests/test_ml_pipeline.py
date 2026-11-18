"""Tests for data loading, leak-free preprocessing, model inference, and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.inference import CardioVisionPredictor
from ml.preprocessing import (
    DEFAULT_DATA_PATH,
    ClinicalValueSanitizer,
    build_preprocessor,
    load_heart_dataset,
    summarize_dataset,
)
from ml.schema import (
    CLINICAL_FEATURES,
    EXCLUDED_COLUMNS,
    build_feature_dataframe,
    validate_patient_input,
)
from ml.train import BASELINE_MODEL_PATH, CHAMPION_PIPELINE_PATH, METADATA_PATH, ROOT_MODEL_PATH

HIGH_RISK_SAMPLE = {
    "age": 64,
    "sex": "Male",
    "cp": "asymptomatic",
    "trestbps": 158.0,
    "chol": 286.0,
    "fbs": True,
    "restecg": "lv hypertrophy",
    "thalch": 108.0,
    "exang": True,
    "oldpeak": 2.6,
    "slope": "flat",
    "ca": 2.0,
    "thal": "reversable defect",
}

LOW_RISK_SAMPLE = {
    "age": 38,
    "sex": "Female",
    "cp": "atypical angina",
    "trestbps": 116.0,
    "chol": 195.0,
    "fbs": False,
    "restecg": "normal",
    "thalch": 176.0,
    "exang": False,
    "oldpeak": 0.0,
    "slope": "upsloping",
    "ca": 0.0,
    "thal": "normal",
}


def test_load_heart_dataset_drops_leaked_columns() -> None:
    X, y = load_heart_dataset(DEFAULT_DATA_PATH)
    assert len(X) == 920
    assert list(X.columns) == list(CLINICAL_FEATURES)
    for col in EXCLUDED_COLUMNS:
        assert col not in X.columns
    assert set(y.unique()) == {0, 1}


def test_dataset_summary_captures_zero_coded_missing() -> None:
    summary = summarize_dataset(DEFAULT_DATA_PATH)
    assert summary["n_rows"] == 920
    assert summary["missing_values"]["chol"]["zero_coded_missing"] == 172
    assert summary["missing_values"]["trestbps"]["zero_coded_missing"] == 1


def test_sanitizer_converts_impossible_zeros_and_normalizes_booleans() -> None:
    df = pd.DataFrame(
        [
            {
                **LOW_RISK_SAMPLE,
                "trestbps": 0,
                "chol": 0,
                "fbs": "TRUE",
                "exang": False,
            }
        ]
    )
    sanitizer = ClinicalValueSanitizer().fit(df)
    out = sanitizer.transform(df)
    assert pd.isna(out.loc[0, "trestbps"])
    assert pd.isna(out.loc[0, "chol"])
    assert out.loc[0, "fbs"] == "True"
    assert out.loc[0, "exang"] == "False"


def test_preprocessor_handles_missing_numeric_and_categorical_values() -> None:
    X, _ = load_heart_dataset(DEFAULT_DATA_PATH)
    preprocessor = build_preprocessor(scale_numeric=True)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()

    sparse_row = pd.DataFrame(
        [
            {
                "age": 55,
                "sex": "Male",
                "cp": "asymptomatic",
                "trestbps": np.nan,
                "chol": np.nan,
                "fbs": np.nan,
                "restecg": np.nan,
                "thalch": np.nan,
                "exang": np.nan,
                "oldpeak": np.nan,
                "slope": np.nan,
                "ca": np.nan,
                "thal": np.nan,
            }
        ]
    )
    row_out = preprocessor.transform(sparse_row)
    assert row_out.shape[0] == 1
    assert not np.isnan(row_out).any()


def test_artifacts_and_preserved_baseline_exist() -> None:
    assert BASELINE_MODEL_PATH.exists(), "Original baseline model must be preserved."
    assert CHAMPION_PIPELINE_PATH.exists(), "Champion pipeline artifact missing."
    assert ROOT_MODEL_PATH.exists(), "Root model.pkl missing."
    assert METADATA_PATH.exists(), "metadata.json missing."


def test_predictor_inference_and_shap_explanation() -> None:
    predictor = CardioVisionPredictor()
    high_res = predictor.predict(HIGH_RISK_SAMPLE, include_explanation=True)
    low_res = predictor.predict(LOW_RISK_SAMPLE, include_explanation=True)

    assert high_res["prediction"] in (0, 1)
    assert low_res["prediction"] in (0, 1)
    assert high_res["disease_probability_pct"] > low_res["disease_probability_pct"]
    assert pytest.approx(
        high_res["disease_probability_pct"] + high_res["no_disease_probability_pct"],
        abs=0.05,
    ) == 100.0
    assert high_res["probability_is_clinically_calibrated"] is False

    exp = high_res["explanation"]
    assert exp is not None
    assert len(exp["contributions"]) == len(CLINICAL_FEATURES)
    assert all(np.isfinite(c["shap_value"]) for c in exp["contributions"])
    assert "NOT medical diagnoses" in exp["disclaimer"]


def test_predictor_handles_missing_optional_values() -> None:
    predictor = CardioVisionPredictor()
    partial = {
        "age": 58,
        "sex": "Male",
        "cp": "asymptomatic",
        "trestbps": None,
        "chol": None,
        "fbs": None,
        "restecg": None,
        "thalch": 130.0,
        "exang": True,
        "oldpeak": 1.5,
        "slope": None,
        "ca": None,
        "thal": None,
    }
    res = predictor.predict(partial, allow_missing=True, include_explanation=False)
    assert 0.0 <= res["disease_probability_pct"] <= 100.0


@pytest.mark.parametrize(
    "bad_override",
    [
        {"age": 5},
        {"age": 150},
        {"age": True},
        {"trestbps": -10},
        {"chol": 9999},
        {"ca": 4},
        {"sex": "Other"},
        {"cp": "unknown_pain"},
        {"fbs": "maybe"},
        {"oldpeak": "not_a_number"},
    ],
)
def test_validation_rejects_invalid_inputs(bad_override: dict) -> None:
    payload = {**LOW_RISK_SAMPLE, **bad_override}
    _, errors = validate_patient_input(payload, allow_missing=False)
    assert len(errors) >= 1
    with pytest.raises(ValueError):
        build_feature_dataframe(payload, allow_missing=False)


def test_validation_rejects_missing_when_disallowed() -> None:
    payload = dict(LOW_RISK_SAMPLE)
    payload.pop("age")
    _, errors = validate_patient_input(payload, allow_missing=False)
    assert any("Age" in err for err in errors)
