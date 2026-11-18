"""Leak-free data loading and preprocessing pipeline for CardioVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.schema import (
    BOOLEAN_LIKE_FEATURES,
    CATEGORICAL_FEATURES,
    CLINICAL_FEATURES,
    EXCLUDED_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    ZERO_AS_MISSING_FEATURES,
    normalize_boolean_value,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "heart.csv"


class ClinicalValueSanitizer(BaseEstimator, TransformerMixin):
    """Sanitize clinical feature DataFrames inside an sklearn Pipeline.

    1. Selects and orders the canonical 13 clinical features.
    2. Converts physiologically impossible values (<= 0) in `trestbps` and `chol`
       to NaN so downstream median imputation fits strictly on training folds.
    3. Normalizes boolean-like columns (`fbs`, `exang`) into consistent string
       categories ('True', 'False', or np.nan) so mixed Python bool/float/str
       inputs never break SimpleImputer or OneHotEncoder.
    4. Coerces numeric columns cleanly to float.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ClinicalValueSanitizer":
        self.feature_names_in_ = np.array(CLINICAL_FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            df = pd.DataFrame(X, columns=list(CLINICAL_FEATURES))
        else:
            df = X.copy()

        # Select canonical clinical features (ignore any extra columns like id/dataset)
        missing_cols = [c for c in CLINICAL_FEATURES if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required clinical feature columns: {missing_cols}")

        df = df[list(CLINICAL_FEATURES)].copy()

        # Numeric coercion & impossible-zero handling
        for col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        for col in ZERO_AS_MISSING_FEATURES:
            df.loc[df[col] <= 0, col] = np.nan

        # Normalize boolean-like columns to uniform strings or np.nan
        for col in BOOLEAN_LIKE_FEATURES:
            df[col] = df[col].map(normalize_boolean_value).astype(object)

        # Normalize remaining categorical columns to stripped strings or np.nan
        for col in CATEGORICAL_FEATURES:
            if col in BOOLEAN_LIKE_FEATURES:
                continue
            df[col] = (
                df[col]
                .map(
                    lambda v: np.nan
                    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))
                    else (str(v).strip() if str(v).strip() else np.nan)
                )
                .astype(object)
            )

        return df

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(CLINICAL_FEATURES, dtype=object)


def load_raw_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw UCI heart disease CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path)


def load_heart_dataset(
    csv_path: str | Path = DEFAULT_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load heart.csv and return (X_clinical, y_binary) without leaked columns.

    Drops `id` (row index leaked with Hungary outcomes) and `dataset`
    (hospital cohort provenance). Converts `num` (0..4) to binary target:
    0 = no heart disease, 1 = heart disease present (num > 0).
    """
    df = load_raw_dataset(csv_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    y = (df[TARGET_COLUMN] > 0).astype(int)
    X = df.drop(columns=[c for c in (*EXCLUDED_COLUMNS, TARGET_COLUMN) if c in df.columns])
    X = X[list(CLINICAL_FEATURES)].copy()
    return X, y


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build a leak-free sklearn preprocessing pipeline for the 13 clinical features."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("sanitizer", ClinicalValueSanitizer()),
            ("columns", column_transformer),
        ]
    )


def summarize_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> Dict[str, Any]:
    """Compute verified summary statistics for the UCI heart.csv dataset."""
    raw = load_raw_dataset(csv_path)
    binary_target = (raw[TARGET_COLUMN] > 0).astype(int)

    missing_summary = {}
    for col in CLINICAL_FEATURES:
        explicit_na = int(raw[col].isna().sum())
        zero_na = int((raw[col] <= 0).sum()) if col in ZERO_AS_MISSING_FEATURES else 0
        total_na = explicit_na + zero_na
        missing_summary[col] = {
            "explicit_missing": explicit_na,
            "zero_coded_missing": zero_na,
            "total_missing": total_na,
            "missing_pct": round(total_na / len(raw) * 100.0, 2),
        }

    cohort_prevalence = {}
    if "dataset" in raw.columns:
        for cohort, grp in raw.groupby("dataset"):
            cohort_prevalence[str(cohort)] = {
                "count": int(len(grp)),
                "positive_rate_pct": round(float((grp[TARGET_COLUMN] > 0).mean() * 100.0), 2),
                "id_target_corr": round(
                    float(grp["id"].corr((grp[TARGET_COLUMN] > 0).astype(int))), 4
                )
                if "id" in grp.columns
                else None,
            }

    return {
        "n_rows": int(len(raw)),
        "n_raw_columns": int(raw.shape[1]),
        "n_clinical_features": len(CLINICAL_FEATURES),
        "excluded_columns": list(EXCLUDED_COLUMNS),
        "target_distribution": {
            "no_disease_0": int((binary_target == 0).sum()),
            "heart_disease_1": int((binary_target == 1).sum()),
            "positive_rate_pct": round(float(binary_target.mean() * 100.0), 2),
        },
        "missing_values": missing_summary,
        "cohort_prevalence": cohort_prevalence,
    }
