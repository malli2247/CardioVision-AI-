"""Explainable AI (SHAP) module for CardioVision AI.

Computes exact or model-agnostic SHAP attributions in the transformed feature
space and aggregates one-hot encoded contributions back to the 13 canonical
clinical features using the Shapley additivity property.

Deployment note: explainers are cached in a module-level dict so Streamlit's
@st.cache_resource can wrap `get_shap_explainer()` once per session, keeping
Cloud startup fast and avoiding repeated KernelExplainer fitting.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ml.schema import CATEGORICAL_FEATURES, CLINICAL_FEATURES, FEATURE_LABELS

# Module-level explainer cache (keyed on classifier object id).
# Populated by get_shap_explainer(); the _get_or_create_explainer helper below
# shares the same dict (aliased via the unified type below).
_EXPLAINER_CACHE: Dict[Any, Tuple[Any, str]] = {}


def get_shap_explainer(
    pipeline: Pipeline,
    background_df: pd.DataFrame,
) -> Tuple[Any, str, np.ndarray, List[str]]:
    """Build (or return cached) the SHAP explainer for the given pipeline.

    Returns: (explainer, method_name, X_bg_transformed, transformed_feature_names)
    This can be called by Streamlit's @st.cache_resource so the KernelExplainer
    background fitting (the slow step) only runs once per deployment session.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    col_transformer = preprocessor.named_steps["columns"]

    clf_id = id(clf)
    if clf_id in _EXPLAINER_CACHE:
        explainer, method = _EXPLAINER_CACHE[clf_id]
    else:
        X_bg = np.asarray(preprocessor.transform(background_df), dtype=float)
        if isinstance(clf, (RandomForestClassifier, GradientBoostingClassifier)):
            explainer = shap.TreeExplainer(clf)
            method = "SHAP TreeExplainer"
        elif isinstance(clf, LogisticRegression):
            explainer = shap.LinearExplainer(clf, X_bg)
            method = "SHAP LinearExplainer"
        else:
            # SVM / other: use small background subset to keep it fast on Cloud
            n_bg = min(25, len(background_df))
            bg_subset = X_bg[:n_bg]
            explainer = shap.KernelExplainer(
                lambda x: clf.predict_proba(x)[:, 1], bg_subset
            )
            method = "SHAP KernelExplainer"
        _EXPLAINER_CACHE[clf_id] = (explainer, method)

    X_bg_full = np.asarray(preprocessor.transform(background_df), dtype=float)
    transformed_names = list(col_transformer.get_feature_names_out())
    return explainer, method, X_bg_full, transformed_names


def _map_transformed_to_original(transformed_names: List[str]) -> List[str]:
    """Map ColumnTransformer output feature names back to the 13 clinical features."""
    mapped: List[str] = []
    for name in transformed_names:
        if name.startswith("num__"):
            mapped.append(name[len("num__") :])
        elif name.startswith("cat__"):
            rest = name[len("cat__") :]
            orig = next((c for c in CATEGORICAL_FEATURES if rest.startswith(f"{c}_")), rest)
            mapped.append(orig)
        else:
            mapped.append(name)
    return mapped


def _extract_positive_class_shap(raw_values: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output across sklearn estimators and SHAP versions to shape (n, m)."""
    if isinstance(raw_values, list):
        # Older SHAP binary classifiers return [class_0_arr, class_1_arr]
        arr = np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)

    if arr.ndim == 3:
        # SHAP >= 0.45 TreeExplainer for RandomForest returns (n_samples, n_features, n_classes)
        arr = arr[:, :, 1]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)
    return arr


def _extract_positive_expected_value(expected_value: Any) -> float:
    """Extract scalar base value for the positive class."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    if arr.size >= 2:
        return float(arr[1])
    return float(arr[0])


def _get_or_create_explainer(
    pipeline: Pipeline,
    X_bg: np.ndarray,
) -> Tuple[Any, str]:
    """Build and cache the appropriate SHAP explainer for the classifier."""
    clf = pipeline.named_steps["classifier"]
    cache_key = (id(clf), int(X_bg.shape[0]))
    if cache_key in _EXPLAINER_CACHE:
        return _EXPLAINER_CACHE[cache_key]

    if isinstance(clf, (RandomForestClassifier, GradientBoostingClassifier)):
        result = (shap.TreeExplainer(clf), "SHAP TreeExplainer")
    elif isinstance(clf, LogisticRegression):
        result = (shap.LinearExplainer(clf, X_bg), "SHAP LinearExplainer")
    else:
        bg_subset = X_bg[: min(25, len(X_bg))]
        result = (
            shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg_subset),
            "SHAP KernelExplainer",
        )

    _EXPLAINER_CACHE[cache_key] = result
    return result


def _compute_transformed_shap(
    pipeline: Pipeline,
    background_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> Tuple[np.ndarray, float, List[str], str]:
    """Compute SHAP matrix for eval_df using the most accurate explainer for the classifier."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    col_transformer = preprocessor.named_steps["columns"]

    X_bg = np.asarray(preprocessor.transform(background_df), dtype=float)
    X_ev = np.asarray(preprocessor.transform(eval_df), dtype=float)
    transformed_names = list(col_transformer.get_feature_names_out())

    explainer, method = _get_or_create_explainer(pipeline, X_bg)
    if isinstance(clf, (RandomForestClassifier, GradientBoostingClassifier, LogisticRegression)):
        raw = explainer.shap_values(X_ev)
    else:
        raw = explainer.shap_values(X_ev, nsamples=100, silent=True)

    shap_mat = _extract_positive_class_shap(raw, X_ev.shape[0], X_ev.shape[1])
    base_val = _extract_positive_expected_value(explainer.expected_value)
    return shap_mat, base_val, transformed_names, method


def _aggregate_shap_matrix(
    shap_mat: np.ndarray,
    transformed_names: List[str],
) -> pd.DataFrame:
    """Aggregate transformed SHAP values to the 13 original clinical features via additivity."""
    orig_map = _map_transformed_to_original(transformed_names)
    agg = {feat: np.zeros(shap_mat.shape[0], dtype=float) for feat in CLINICAL_FEATURES}
    for col_idx, orig_feat in enumerate(orig_map):
        if orig_feat in agg:
            agg[orig_feat] += shap_mat[:, col_idx]
    return pd.DataFrame(agg)


def compute_global_shap_importance(
    pipeline: Pipeline,
    background_df: pd.DataFrame,
    eval_df: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Compute mean absolute SHAP importance per clinical feature across eval_df."""
    shap_mat, _, transformed_names, method = _compute_transformed_shap(
        pipeline, background_df, eval_df
    )
    agg_df = _aggregate_shap_matrix(shap_mat, transformed_names)
    mean_abs = agg_df.abs().mean(axis=0)
    total = float(mean_abs.sum()) or 1.0

    results = []
    for feat, val in mean_abs.sort_values(ascending=False).items():
        results.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "mean_abs_shap": round(float(val), 5),
                "relative_share_pct": round(float(val / total * 100.0), 2),
                "method": method,
            }
        )
    return results


def explain_single_prediction(
    pipeline: Pipeline,
    background_df: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute local SHAP feature attributions for a single patient row."""
    if len(sample_df) != 1:
        raise ValueError("explain_single_prediction expects a single-row DataFrame.")

    shap_mat, base_val, transformed_names, method = _compute_transformed_shap(
        pipeline, background_df, sample_df
    )
    agg_df = _aggregate_shap_matrix(shap_mat, transformed_names)
    row_shap = agg_df.iloc[0]

    contributions = []
    for feat in CLINICAL_FEATURES:
        val = float(row_shap[feat])
        raw_input = sample_df.iloc[0][feat]
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "input_value": None if pd.isna(raw_input) else str(raw_input),
                "shap_value": round(val, 5),
                "abs_shap": round(abs(val), 5),
                "direction": "Increases Risk Estimate" if val > 0 else "Decreases Risk Estimate",
            }
        )

    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
    top_increasing = [c for c in contributions if c["shap_value"] > 0][:3]
    top_decreasing = [c for c in contributions if c["shap_value"] < 0][:3]

    return {
        "method": method,
        "base_value": round(base_val, 5),
        "contributions": contributions,
        "top_increasing": top_increasing,
        "top_decreasing": top_decreasing,
        "disclaimer": (
            "Feature attributions explain how this machine learning model weighted inputs "
            "relative to its training dataset. They are mathematical model explanations, "
            "NOT medical diagnoses or causal clinical conclusions."
        ),
    }


def plot_global_shap_importance(global_shap: List[Dict[str, Any]]) -> go.Figure:
    """Plot horizontal bar chart of global mean |SHAP| feature importance."""
    ordered = list(reversed(global_shap))
    labels = [item["label"] for item in ordered]
    values = [item["mean_abs_shap"] for item in ordered]
    shares = [f"{item['relative_share_pct']:.1f}%" for item in ordered]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=values,
                colorscale=[[0, "#1e3a8a"], [0.5, "#0284c7"], [1, "#38bdf8"]],
            ),
            text=shares,
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<br>Share: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Global Feature Importance (Mean |SHAP| on Holdout Set)",
        xaxis=dict(title="Mean |SHAP Value|", gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=440,
        margin=dict(t=55, b=40, l=180, r=55),
    )
    return fig


def plot_local_shap_explanation(explanation: Dict[str, Any], top_n: int = 10) -> go.Figure:
    """Plot diverging bar chart of individual prediction SHAP contributions."""
    top_items = list(reversed(explanation["contributions"][:top_n]))
    labels = [f"{item['label']} ({item['input_value']})" for item in top_items]
    values = [item["shap_value"] for item in top_items]
    colors = ["#f43f5e" if v > 0 else "#10b981" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1.5)
    fig.update_layout(
        title=f"Individual Prediction Feature Contributions ({explanation['method']})",
        xaxis=dict(
            title="SHAP Contribution (← Decreases Risk | Increases Risk →)",
            gridcolor="rgba(255,255,255,0.08)",
            zeroline=False,
        ),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=430,
        margin=dict(t=55, b=45, l=220, r=65),
    )
    return fig
