"""Evaluation metrics and Plotly visualizations for CardioVision AI."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification and calibration metrics."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_proba)

    # Calibration curve (reliability diagram)
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=8, strategy="uniform")

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["No Disease (0)", "Heart Disease (1)"],
            output_dict=True,
            zero_division=0,
        ),
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
        },
        "pr_curve": {
            "precision": [round(float(v), 4) for v in pr_prec],
            "recall": [round(float(v), 4) for v in pr_rec],
        },
        "calibration_curve": {
            "prob_pred": [round(float(v), 4) for v in prob_pred],
            "prob_true": [round(float(v), 4) for v in prob_true],
        },
    }


def plot_model_comparison(models_summary: Dict[str, Any]) -> go.Figure:
    """Create a grouped bar chart comparing CV and Holdout metrics across models."""
    names = list(models_summary.keys())
    metrics = [
        ("Holdout ROC-AUC", "test", "roc_auc", "#38bdf8"),
        ("CV ROC-AUC", "cv", "roc_auc_mean", "#818cf8"),
        ("Holdout F1", "test", "f1", "#34d399"),
        ("Holdout Recall", "test", "recall", "#f59e0b"),
        ("Holdout Accuracy", "test", "accuracy", "#fb7185"),
    ]

    fig = go.Figure()
    for label, section, key, color in metrics:
        vals = [models_summary[n][section][key] * 100.0 for n in names]
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Model Comparison (Stratified 5-Fold CV & Holdout Test Set)",
        yaxis=dict(title="Score (%)", range=[0, 108], gridcolor="rgba(255,255,255,0.08)"),
        xaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=430,
        margin=dict(t=75, b=40, l=50, r=20),
    )
    return fig


def plot_roc_curves(models_summary: Dict[str, Any]) -> go.Figure:
    """Plot overlaid ROC curves for all evaluated models."""
    palette = ["#38bdf8", "#34d399", "#f59e0b", "#f472b6", "#a78bfa"]
    fig = go.Figure()

    for idx, (name, info) in enumerate(models_summary.items()):
        roc = info["test"]["roc_curve"]
        auc_val = info["test"]["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc_val:.3f})",
                line=dict(color=palette[idx % len(palette)], width=2.8),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.500)",
            line=dict(color="#64748b", width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        title="Holdout ROC Curves",
        xaxis=dict(title="False Positive Rate", range=[0, 1], gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title="True Positive Rate", range=[0, 1.02], gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(x=0.45, y=0.05, bgcolor="rgba(15,23,42,0.75)"),
        height=400,
        margin=dict(t=55, b=45, l=50, r=20),
    )
    return fig


def plot_confusion_matrix(cm: Dict[str, int], model_name: str) -> go.Figure:
    """Render an annotated confusion matrix heatmap."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    labels = [
        [f"TN: {cm['tn']}", f"FP: {cm['fp']}"],
        [f"FN: {cm['fn']}", f"TP: {cm['tp']}"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: No Disease", "Predicted: Heart Disease"],
            y=["Actual: No Disease", "Actual: Heart Disease"],
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=15, color="white"),
            colorscale=[[0, "#0f172a"], [0.5, "#1d4ed8"], [1, "#0ea5e9"]],
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"Holdout Confusion Matrix — {model_name}",
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=370,
        margin=dict(t=55, b=40, l=120, r=20),
    )
    return fig


def plot_calibration_curve(models_summary: Dict[str, Any], champion_name: str) -> go.Figure:
    """Plot probability calibration reliability diagram for the champion model."""
    cal = models_summary[champion_name]["test"]["calibration_curve"]
    brier = models_summary[champion_name]["test"]["brier_score"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(color="#64748b", dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cal["prob_pred"],
            y=cal["prob_true"],
            mode="lines+markers",
            name=f"{champion_name} (Brier = {brier:.3f})",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=9, color="#34d399"),
        )
    )
    fig.update_layout(
        title="Probability Calibration Reliability Diagram (Holdout Set)",
        xaxis=dict(title="Mean Predicted Probability", range=[0, 1], gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title="Observed Positive Frequency", range=[0, 1], gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(x=0.05, y=0.95, bgcolor="rgba(15,23,42,0.75)"),
        height=370,
        margin=dict(t=55, b=45, l=55, r=20),
    )
    return fig
