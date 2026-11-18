"""Unified inference client for Streamlit: local in-process or FastAPI HTTP."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Tuple

import requests

from ml.inference import CardioVisionPredictor

logger = logging.getLogger(__name__)


def get_configured_api_url() -> str:
    """Return configured FastAPI backend URL if set via CARDIOVISION_API_URL."""
    return os.getenv("CARDIOVISION_API_URL", "").strip().rstrip("/")


def run_prediction(
    payload: Dict[str, Any],
    local_predictor: CardioVisionPredictor,
    include_explanation: bool = True,
) -> Tuple[Dict[str, Any], str]:
    """Execute prediction via FastAPI when configured, otherwise via local pipeline.

    Returns:
        (prediction_result_dict, execution_mode_label)
    """
    api_url = get_configured_api_url()
    if api_url:
        api_payload = {
            **payload,
            "fbs": str(payload.get("fbs")).lower() == "true"
            if payload.get("fbs") is not None
            else None,
            "exang": str(payload.get("exang")).lower() == "true"
            if payload.get("exang") is not None
            else None,
            "include_explanation": include_explanation,
        }
        try:
            resp = requests.post(
                f"{api_url}/predict",
                json=api_payload,
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json(), f"FastAPI Backend ({api_url})"
        except requests.RequestException as exc:
            logger.warning(
                "FastAPI backend unavailable (%s); falling back to local pipeline.",
                type(exc).__name__,
            )

    result = local_predictor.predict(
        payload,
        allow_missing=True,
        include_explanation=include_explanation,
    )
    return result, "Local In-Process Pipeline"
