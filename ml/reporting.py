"""Structured report generation utilities (TXT and JSON) for CardioVision AI."""

from __future__ import annotations

import json
from typing import Any, Dict

from ml.schema import CLINICAL_FEATURES, FEATURE_SPECS


def generate_text_report(result: Dict[str, Any]) -> str:
    """Build a clean, auditable educational plain-text assessment report."""
    lines = [
        "================================================================",
        "  CARDIOVISION AI — EDUCATIONAL HEART RISK ASSESSMENT REPORT",
        "================================================================",
        f"Generated At (UTC) : {result.get('generated_at_utc', 'N/A')}",
        f"Model              : {result.get('model_name', 'N/A')}",
        f"Model Version      : v{result.get('model_version', 'N/A')}",
        "",
        "--- EDUCATIONAL RISK ESTIMATE ---",
        f"Classification     : {result.get('prediction_label', 'N/A')}",
        f"Risk Tier          : {result.get('risk_band', 'N/A')}",
        f"Disease Risk Score : {result.get('disease_probability_pct', 0.0):.2f}% "
        "(uncalibrated model probability)",
        f"No-Disease Score   : {result.get('no_disease_probability_pct', 0.0):.2f}%",
        "",
        "--- SUBMITTED INPUT PARAMETERS ---",
    ]

    inputs = result.get("inputs", {})
    for feat in CLINICAL_FEATURES:
        spec = FEATURE_SPECS[feat]
        val = inputs.get(feat, "Not provided")
        unit_str = f" {spec.unit}" if spec.unit and val is not None else ""
        lines.append(f"{spec.label:38s}: {val}{unit_str}")

    explanation = result.get("explanation")
    if explanation and explanation.get("contributions"):
        lines.extend(
            [
                "",
                f"--- TOP MODEL FEATURE CONTRIBUTIONS ({explanation.get('method', 'SHAP')}) ---",
                "(Mathematical model attributions — NOT clinical diagnoses)",
            ]
        )
        for item in explanation["contributions"][:5]:
            lines.append(
                f"  - {item['label']} ({item['input_value']}): "
                f"{item['shap_value']:+.4f} ({item['direction']})"
            )

    lines.extend(
        [
            "",
            "--- IMPORTANT DISCLAIMER ---",
            result.get(
                "disclaimer",
                "Educational ML demonstration only. Not medical advice or clinical diagnosis.",
            ),
            "================================================================",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_json_report(result: Dict[str, Any]) -> str:
    """Serialize the prediction result into formatted JSON for download."""
    return json.dumps(result, indent=2)
