"""Shared inference and model-loading service for CardioVision AI.

Used both directly by the Streamlit dashboard (default single-process mode for
Streamlit Community Cloud) and by the FastAPI backend service.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.preprocessing import REPO_ROOT
from ml.schema import (
    CLINICAL_FEATURES,
    MODEL_VERSION,
    build_feature_dataframe,
)

logger = logging.getLogger(__name__)

MODEL_DIR = REPO_ROOT / "ml" / "model"
CHAMPION_PIPELINE_PATH = MODEL_DIR / "champion_pipeline.joblib"
ROOT_MODEL_PATH = REPO_ROOT / "model.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"
SHAP_BACKGROUND_PATH = MODEL_DIR / "shap_background.csv"

EDUCATIONAL_DISCLAIMER = (
    "CardioVision AI is an educational machine learning demonstration trained on "
    "the public UCI Heart Disease dataset. Risk scores are NOT medically calibrated "
    "probabilities, clinical diagnoses, or medical advice. Always consult a qualified "
    "healthcare professional for clinical evaluation."
)


def classify_risk_band(disease_probability_pct: float) -> str:
    """Map model disease probability score (0-100%) to a clear educational tier."""
    if disease_probability_pct < 35.0:
        return "Lower Estimated Risk"
    if disease_probability_pct < 65.0:
        return "Moderate Estimated Risk"
    return "Elevated Estimated Risk"


class CardioVisionPredictor:
    """Stateful loader and inference wrapper for the versioned champion pipeline."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        metadata_path: Path = METADATA_PATH,
        background_path: Path = SHAP_BACKGROUND_PATH,
    ) -> None:
        self.model_path = self._resolve_model_path(model_path)
        self.metadata_path = Path(metadata_path)
        self.background_path = Path(background_path)
        self._pipeline: Optional[Pipeline] = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._background_df: Optional[pd.DataFrame] = None

    @staticmethod
    def _resolve_model_path(explicit_path: Optional[Path]) -> Path:
        if explicit_path is not None:
            return Path(explicit_path)
        if CHAMPION_PIPELINE_PATH.exists():
            return CHAMPION_PIPELINE_PATH
        return ROOT_MODEL_PATH

    @property
    def pipeline(self) -> Pipeline:
        if self._pipeline is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained model artifact not found at {self.model_path}. "
                    "Run `python train_model.py` first."
                )
            self._pipeline = joblib.load(self.model_path)
            logger.info("Loaded model pipeline artifact from %s", self.model_path.name)
        return self._pipeline

    @property
    def metadata(self) -> Dict[str, Any]:
        if self._metadata is None:
            if self.metadata_path.exists():
                with open(self.metadata_path, "r", encoding="utf-8") as fh:
                    self._metadata = json.load(fh)
            else:
                self._metadata = {
                    "model_version": MODEL_VERSION,
                    "champion_model": type(self.pipeline.named_steps["classifier"]).__name__,
                    "training_config": {"clinical_features": list(CLINICAL_FEATURES)},
                }
        return self._metadata

    @property
    def background_df(self) -> Optional[pd.DataFrame]:
        if self._background_df is None and self.background_path.exists():
            self._background_df = pd.read_csv(self.background_path)
        return self._background_df

    def predict(
        self,
        payload: Dict[str, Any],
        allow_missing: bool = False,
        include_explanation: bool = True,
    ) -> Dict[str, Any]:
        """Validate inputs, execute the ML pipeline, and optionally attach SHAP attributions."""
        sample_df = build_feature_dataframe(payload, allow_missing=allow_missing)
        pipe = self.pipeline

        pred_class = int(pipe.predict(sample_df)[0])
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba(sample_df)[0]
            prob_no_disease = round(float(probs[0]) * 100.0, 2)
            prob_disease = round(float(probs[1]) * 100.0, 2)
            predicted_class_score = round(float(probs[pred_class]) * 100.0, 2)
        else:
            prob_disease = 100.0 if pred_class == 1 else 0.0
            prob_no_disease = 100.0 - prob_disease
            predicted_class_score = 100.0

        explanation = None
        if include_explanation and self.background_df is not None:
            try:
                from ml.explainability import explain_single_prediction

                explanation = explain_single_prediction(pipe, self.background_df, sample_df)
            except Exception as exc:
                logger.warning("SHAP local explanation unavailable: %s", type(exc).__name__)

        # Privacy-safe log: log ONLY outcome summary, never patient inputs!
        logger.info(
            "Inference completed | model=%s | version=%s | pred_class=%d | risk_score=%.2f%%",
            self.metadata.get("champion_model", "unknown"),
            self.metadata.get("model_version", MODEL_VERSION),
            pred_class,
            prob_disease,
        )

        sanitized_inputs = {
            col: (None if pd.isna(sample_df.iloc[0][col]) else sample_df.iloc[0][col])
            for col in CLINICAL_FEATURES
        }
        # Ensure native Python types for JSON serialization
        for k, v in sanitized_inputs.items():
            if hasattr(v, "item"):
                sanitized_inputs[k] = v.item()

        return {
            "prediction": pred_class,
            "prediction_label": (
                "Elevated Heart Disease Risk Pattern"
                if pred_class == 1
                else "Lower Heart Disease Risk Pattern"
            ),
            "risk_band": classify_risk_band(prob_disease),
            "disease_probability_pct": prob_disease,
            "no_disease_probability_pct": prob_no_disease,
            "predicted_class_score_pct": predicted_class_score,
            "probability_is_clinically_calibrated": False,
            "model_name": self.metadata.get("champion_model", "Unknown"),
            "model_version": self.metadata.get("model_version", MODEL_VERSION),
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "inputs": sanitized_inputs,
            "explanation": explanation,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }
