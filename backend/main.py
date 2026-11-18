"""FastAPI application entry point for CardioVision AI."""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes.predictions import router as predictions_router
from ml.schema import MODEL_VERSION

logging.basicConfig(
    level=os.getenv("CARDIOVISION_LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="CardioVision AI API",
        version=MODEL_VERSION,
        description=(
            "Educational heart disease risk prediction and Explainable AI (SHAP) "
            "REST API trained on the public UCI Heart Disease dataset. "
            "Not for clinical diagnosis or medical use."
        ),
    )

    allowed_origins = [
        origin.strip()
        for origin in os.getenv(
            "CARDIOVISION_CORS_ORIGINS",
            "http://localhost:8501,http://127.0.0.1:8501",
        ).split(",")
        if origin.strip()
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(predictions_router)
    return app


app = create_app()
