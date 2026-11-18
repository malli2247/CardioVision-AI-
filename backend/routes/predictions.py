"""REST API endpoints for health, model metadata, evaluation metrics, and predictions."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException

from backend.schemas.prediction import (
    HealthResponse,
    PatientPredictionRequest,
    PredictionResponse,
)
from backend.services.predictor import get_predictor
from ml.inference import CardioVisionPredictor

router = APIRouter(tags=["CardioVision AI"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    predictor: CardioVisionPredictor = Depends(get_predictor),
) -> HealthResponse:
    """Return service liveness and loaded model status."""
    meta = predictor.metadata
    return HealthResponse(
        status="ok",
        model_loaded=predictor.pipeline is not None,
        model_name=str(meta.get("champion_model", "Unknown")),
        model_version=str(meta.get("model_version", "2.0.0")),
    )


@router.get("/model-info")
def model_info(
    predictor: CardioVisionPredictor = Depends(get_predictor),
) -> Dict[str, Any]:
    """Return model version, feature schema, training config, and selection rationale."""
    meta = predictor.metadata
    return {
        "model_version": meta.get("model_version"),
        "champion_model": meta.get("champion_model"),
        "selection_criterion": meta.get("selection_criterion"),
        "selection_rationale": meta.get("selection_rationale"),
        "trained_at_utc": meta.get("trained_at_utc"),
        "environment": meta.get("environment"),
        "training_config": meta.get("training_config"),
        "probability_calibration_note": meta.get("probability_calibration_note"),
        "global_shap_importance": meta.get("global_shap_importance", []),
    }


@router.get("/model-metrics")
def model_metrics(
    predictor: CardioVisionPredictor = Depends(get_predictor),
) -> Dict[str, Any]:
    """Return verified CV and holdout evaluation metrics for all compared models."""
    meta = predictor.metadata
    return {
        "model_version": meta.get("model_version"),
        "champion_model": meta.get("champion_model"),
        "baseline_audit": meta.get("baseline_audit", {}),
        "models": meta.get("models", {}),
        "dataset_summary": meta.get("dataset_summary", {}),
    }


@router.post("/predict", response_model=PredictionResponse)
def predict_risk(
    request: PatientPredictionRequest,
    predictor: CardioVisionPredictor = Depends(get_predictor),
) -> Dict[str, Any]:
    """Run leak-free preprocessing, risk estimation, and optional SHAP explanation."""
    payload = request.model_dump(exclude={"include_explanation"})
    try:
        return predictor.predict(
            payload,
            allow_missing=True,
            include_explanation=request.include_explanation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Inference failed unexpectedly. Please check server logs.",
        ) from exc
