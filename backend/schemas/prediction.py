"""Pydantic v2 schemas for CardioVision AI prediction and metadata endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class PatientPredictionRequest(BaseModel):
    """Validated clinical input schema for heart disease risk estimation."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=18, le=100, description="Patient age in years")
    sex: Literal["Male", "Female"] = Field(..., description="Biological sex")
    cp: Literal[
        "typical angina",
        "atypical angina",
        "non-anginal",
        "asymptomatic",
    ] = Field(..., description="Chest pain type")
    trestbps: Optional[float] = Field(
        None, ge=70.0, le=240.0, description="Resting systolic blood pressure (mm Hg)"
    )
    chol: Optional[float] = Field(
        None, ge=80.0, le=650.0, description="Serum cholesterol (mg/dL)"
    )
    fbs: Optional[bool] = Field(
        None, description="Fasting blood sugar > 120 mg/dL"
    )
    restecg: Optional[Literal["normal", "st-t abnormality", "lv hypertrophy"]] = Field(
        None, description="Resting ECG result"
    )
    thalch: Optional[float] = Field(
        None, ge=50.0, le=230.0, description="Maximum heart rate achieved (bpm)"
    )
    exang: Optional[bool] = Field(
        None, description="Exercise-induced angina"
    )
    oldpeak: Optional[float] = Field(
        None, ge=-3.0, le=6.5, description="ST depression induced by exercise (mm)"
    )
    slope: Optional[Literal["upsloping", "flat", "downsloping"]] = Field(
        None, description="Peak exercise ST segment slope"
    )
    ca: Optional[float] = Field(
        None, ge=0.0, le=3.0, description="Major vessels colored by fluoroscopy (0-3)"
    )
    thal: Optional[Literal["normal", "fixed defect", "reversable defect"]] = Field(
        None, description="Thalassemia stress test defect"
    )
    include_explanation: bool = Field(
        True, description="Include local SHAP feature attributions"
    )


class FeatureContribution(BaseModel):
    feature: str
    label: str
    input_value: Optional[str]
    shap_value: float
    abs_shap: float
    direction: str


class ExplanationResponse(BaseModel):
    method: str
    base_value: float
    contributions: List[FeatureContribution]
    top_increasing: List[FeatureContribution]
    top_decreasing: List[FeatureContribution]
    disclaimer: str


class PredictionResponse(BaseModel):
    prediction: int
    prediction_label: str
    risk_band: str
    disease_probability_pct: float
    no_disease_probability_pct: float
    predicted_class_score_pct: float
    probability_is_clinically_calibrated: bool
    model_name: str
    model_version: str
    generated_at_utc: str
    inputs: Dict[str, Any]
    explanation: Optional[ExplanationResponse] = None
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
