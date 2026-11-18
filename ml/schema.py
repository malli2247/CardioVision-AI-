"""Canonical feature schema and input validation for CardioVision AI.

This module is the single source of truth shared across training, inference,
explainability, the Streamlit dashboard, and the FastAPI service.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

MODEL_VERSION = "2.0.0"

# Columns explicitly excluded from modeling to prevent target leakage and
# cohort confounding (see Phase 1 Audit Report).
EXCLUDED_COLUMNS: Tuple[str, ...] = ("id", "dataset")
TARGET_COLUMN: str = "num"

NUMERIC_FEATURES: Tuple[str, ...] = (
    "age",
    "trestbps",
    "chol",
    "thalch",
    "oldpeak",
    "ca",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal",
)

CLINICAL_FEATURES: Tuple[str, ...] = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)

BOOLEAN_LIKE_FEATURES: Tuple[str, ...] = ("fbs", "exang")
ZERO_AS_MISSING_FEATURES: Tuple[str, ...] = ("trestbps", "chol")


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata and validation constraints for one clinical input feature."""

    name: str
    label: str
    kind: str  # "numeric" | "categorical" | "boolean"
    description: str
    unit: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    default: Any = None
    choices: Optional[Tuple[str, ...]] = None
    step: Optional[float] = None


FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "age": FeatureSpec(
        name="age",
        label="Age",
        kind="numeric",
        description="Patient age in years.",
        unit="years",
        min_value=18,
        max_value=100,
        default=54,
        step=1,
    ),
    "sex": FeatureSpec(
        name="sex",
        label="Sex",
        kind="categorical",
        description="Biological sex recorded in the UCI dataset.",
        choices=("Male", "Female"),
        default="Male",
    ),
    "cp": FeatureSpec(
        name="cp",
        label="Chest Pain Type",
        kind="categorical",
        description="Reported chest pain presentation category.",
        choices=(
            "typical angina",
            "atypical angina",
            "non-anginal",
            "asymptomatic",
        ),
        default="non-anginal",
    ),
    "trestbps": FeatureSpec(
        name="trestbps",
        label="Resting Blood Pressure",
        kind="numeric",
        description="Resting systolic blood pressure on admission.",
        unit="mm Hg",
        min_value=70.0,
        max_value=240.0,
        default=130.0,
        step=1.0,
    ),
    "chol": FeatureSpec(
        name="chol",
        label="Serum Cholesterol",
        kind="numeric",
        description="Serum total cholesterol concentration.",
        unit="mg/dL",
        min_value=80.0,
        max_value=650.0,
        default=220.0,
        step=1.0,
    ),
    "fbs": FeatureSpec(
        name="fbs",
        label="Fasting Blood Sugar > 120 mg/dL",
        kind="boolean",
        description="Whether fasting blood sugar exceeds 120 mg/dL.",
        choices=("True", "False"),
        default="False",
    ),
    "restecg": FeatureSpec(
        name="restecg",
        label="Resting ECG Result",
        kind="categorical",
        description="Resting electrocardiographic findings.",
        choices=("normal", "st-t abnormality", "lv hypertrophy"),
        default="normal",
    ),
    "thalch": FeatureSpec(
        name="thalch",
        label="Maximum Heart Rate Achieved",
        kind="numeric",
        description="Peak heart rate recorded during exercise testing.",
        unit="bpm",
        min_value=50.0,
        max_value=230.0,
        default=145.0,
        step=1.0,
    ),
    "exang": FeatureSpec(
        name="exang",
        label="Exercise-Induced Angina",
        kind="boolean",
        description="Whether angina symptoms were triggered by exercise.",
        choices=("True", "False"),
        default="False",
    ),
    "oldpeak": FeatureSpec(
        name="oldpeak",
        label="ST Depression (Oldpeak)",
        kind="numeric",
        description="ST depression induced by exercise relative to rest.",
        unit="mm",
        min_value=-3.0,
        max_value=6.5,
        default=0.8,
        step=0.1,
    ),
    "slope": FeatureSpec(
        name="slope",
        label="ST Segment Slope",
        kind="categorical",
        description="Slope of the peak exercise ST segment.",
        choices=("upsloping", "flat", "downsloping"),
        default="flat",
    ),
    "ca": FeatureSpec(
        name="ca",
        label="Major Vessels Colored (Fluoroscopy)",
        kind="numeric",
        description="Number of major vessels (0-3) colored by fluoroscopy.",
        unit="vessels",
        min_value=0.0,
        max_value=3.0,
        default=0.0,
        step=1.0,
    ),
    "thal": FeatureSpec(
        name="thal",
        label="Thalassemia Stress Test",
        kind="categorical",
        description="Thallium stress test defect classification.",
        choices=("normal", "fixed defect", "reversable defect"),
        default="normal",
    ),
}

FEATURE_LABELS: Dict[str, str] = {k: v.label for k, v in FEATURE_SPECS.items()}


def normalize_boolean_value(value: Any) -> Any:
    """Normalize boolean-like values to 'True', 'False', or np.nan."""
    if value is None:
        return np.nan
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return "True" if int(value) == 1 else "False"
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "1", "yes", "t"):
            return "True"
        if cleaned in ("false", "0", "no", "f"):
            return "False"
        if cleaned in ("", "nan", "none", "null", "unknown"):
            return np.nan
    return value


def validate_patient_input(
    payload: Dict[str, Any],
    allow_missing: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Validate and normalize a single patient input dictionary.

    Returns:
        (normalized_dict, error_messages)
    """
    errors: List[str] = []
    normalized: Dict[str, Any] = {}

    if not isinstance(payload, dict):
        return {}, ["Input payload must be a dictionary."]

    # Accept legacy alias 'thalach' if 'thalch' not provided
    working = dict(payload)
    if "thalch" not in working and "thalach" in working:
        working["thalch"] = working["thalach"]

    for feat in CLINICAL_FEATURES:
        spec = FEATURE_SPECS[feat]
        raw_val = working.get(feat, None)

        is_missing = raw_val is None or (
            isinstance(raw_val, (float, np.floating)) and np.isnan(raw_val)
        ) or (isinstance(raw_val, str) and raw_val.strip() == "")

        if is_missing:
            if allow_missing:
                normalized[feat] = np.nan
                continue
            errors.append(f"'{spec.label}' ({feat}) is required.")
            continue

        if spec.kind == "numeric":
            if isinstance(raw_val, bool):
                errors.append(f"'{spec.label}' ({feat}) must be numeric, not boolean.")
                continue
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError):
                errors.append(f"'{spec.label}' ({feat}) must be a valid number.")
                continue
            if not np.isfinite(num_val):
                errors.append(f"'{spec.label}' ({feat}) must be a finite number.")
                continue
            if spec.min_value is not None and num_val < spec.min_value:
                errors.append(
                    f"'{spec.label}' ({feat}) must be >= {spec.min_value} {spec.unit}.".strip()
                )
                continue
            if spec.max_value is not None and num_val > spec.max_value:
                errors.append(
                    f"'{spec.label}' ({feat}) must be <= {spec.max_value} {spec.unit}.".strip()
                )
                continue
            normalized[feat] = int(round(num_val)) if feat == "age" else float(num_val)

        elif spec.kind == "boolean":
            norm_bool = normalize_boolean_value(raw_val)
            if norm_bool not in ("True", "False"):
                errors.append(
                    f"'{spec.label}' ({feat}) must be True or False (got {raw_val!r})."
                )
                continue
            normalized[feat] = norm_bool

        elif spec.kind == "categorical":
            str_val = str(raw_val).strip()
            if spec.choices and str_val not in spec.choices:
                errors.append(
                    f"'{spec.label}' ({feat}) must be one of {list(spec.choices)} (got {raw_val!r})."
                )
                continue
            normalized[feat] = str_val

    return normalized, errors


def build_feature_dataframe(
    payload: Dict[str, Any],
    allow_missing: bool = False,
) -> pd.DataFrame:
    """Validate a patient dict and return a single-row DataFrame matching training schema."""
    normalized, errors = validate_patient_input(payload, allow_missing=allow_missing)
    if errors:
        raise ValueError("Invalid patient input: " + "; ".join(errors))
    ordered = {col: [normalized[col]] for col in CLINICAL_FEATURES}
    return pd.DataFrame(ordered)
