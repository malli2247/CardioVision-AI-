"""Cached predictor service shared across FastAPI routes."""

from __future__ import annotations

from functools import lru_cache

from ml.inference import CardioVisionPredictor


@lru_cache(maxsize=1)
def get_predictor() -> CardioVisionPredictor:
    """Return a lazily initialized singleton CardioVisionPredictor instance."""
    predictor = CardioVisionPredictor()
    # Warm up model artifact on first access
    _ = predictor.pipeline
    return predictor
