"""Interactive Plotly chart builders for patient analysis and dataset EDA."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_risk_gauge(disease_probability_pct: float) -> go.Figure:
    """Render an educational risk score gauge (0-100%)."""
    bar_color = (
        "#10b981"
        if disease_probability_pct < 35
        else ("#f59e0b" if disease_probability_pct < 65 else "#f43f5e")
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=disease_probability_pct,
            number={"suffix": "%", "font": {"size": 40, "color": "#f8fafc"}},
            title={
                "text": "Estimated Risk Score (Uncalibrated)",
                "font": {"size": 15, "color": "#cbd5e1"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.22)"},
                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [65, 100], "color": "rgba(244, 63, 94, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=310,
        margin=dict(t=45, b=15, l=25, r=25),
    )
    return fig


def plot_probability_breakdown(
    disease_prob: float,
    no_disease_prob: float,
) -> go.Figure:
    """Render a donut chart showing positive vs negative class score split."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Heart Disease Pattern", "No-Disease Pattern"],
                values=[disease_prob, no_disease_prob],
                hole=0.68,
                marker=dict(colors=["#f43f5e", "#10b981"]),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Score: %{value:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Model Output Probability Split",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        height=320,
        margin=dict(t=45, b=40, l=15, r=15),
    )
    return fig


def plot_patient_vs_cohort(
    inputs: Dict[str, Any],
    dataset_medians: Dict[str, float],
) -> go.Figure:
    """Compare submitted patient numeric metrics against UCI dataset medians."""
    metrics = [
        ("Age (yrs)", "age"),
        ("Resting BP (mm Hg)", "trestbps"),
        ("Cholesterol (mg/dL)", "chol"),
        ("Max Heart Rate (bpm)", "thalch"),
    ]
    labels = [m[0] for m in metrics]
    patient_vals = [float(inputs.get(m[1]) or 0.0) for m in metrics]
    cohort_vals = [float(dataset_medians.get(m[1], 0.0)) for m in metrics]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Submitted Input",
            x=labels,
            y=patient_vals,
            marker_color="#38bdf8",
            text=[f"{v:.0f}" for v in patient_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="UCI Dataset Median",
            x=labels,
            y=cohort_vals,
            marker_color="#64748b",
            text=[f"{v:.0f}" for v in cohort_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Submitted Parameters vs. UCI Dataset Medians",
        yaxis=dict(title="Value", gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(t=60, b=35, l=45, r=20),
    )
    return fig


def plot_target_by_age(raw_df: pd.DataFrame) -> go.Figure:
    """Plot age distribution grouped by binary heart disease outcome."""
    df = raw_df.copy()
    df["Outcome"] = df["num"].apply(lambda v: "Heart Disease (num > 0)" if v > 0 else "No Disease (num = 0)")
    fig = px.histogram(
        df,
        x="age",
        color="Outcome",
        nbins=22,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={
            "No Disease (num = 0)": "#10b981",
            "Heart Disease (num > 0)": "#f43f5e",
        },
        title="Age Distribution by Target Outcome (UCI Dataset, n = 920)",
    )
    fig.update_layout(
        xaxis=dict(title="Age (years)", gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title="Record Count", gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350,
        margin=dict(t=65, b=40, l=45, r=20),
    )
    return fig


def plot_cp_disease_rate(raw_df: pd.DataFrame) -> go.Figure:
    """Plot observed heart disease prevalence by chest pain category."""
    df = raw_df.copy()
    df["target"] = (df["num"] > 0).astype(int)
    grouped = (
        df.groupby("cp", as_index=False)["target"]
        .agg(rate="mean", count="count")
        .sort_values("rate", ascending=True)
    )
    grouped["rate_pct"] = grouped["rate"] * 100.0

    fig = go.Figure(
        go.Bar(
            x=grouped["rate_pct"],
            y=grouped["cp"],
            orientation="h",
            marker_color=["#10b981", "#38bdf8", "#f59e0b", "#f43f5e"][: len(grouped)],
            text=[f"{r:.1f}% (n={c})" for r, c in zip(grouped["rate_pct"], grouped["count"])],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Observed Positive Rate by Chest Pain Type (UCI Dataset)",
        xaxis=dict(title="Heart Disease Prevalence (%)", range=[0, 108], gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=350,
        margin=dict(t=55, b=40, l=130, r=45),
    )
    return fig


def plot_missing_profile(missing_summary: Dict[str, Any]) -> go.Figure:
    """Visualize explicit vs zero-coded missing values across clinical features."""
    rows = []
    for feat, info in missing_summary.items():
        if info["total_missing"] > 0:
            rows.append(
                {
                    "feature": feat,
                    "explicit": info["explicit_missing"],
                    "zero_coded": info["zero_coded_missing"],
                    "total": info["total_missing"],
                }
            )
    rows.sort(key=lambda r: r["total"], reverse=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Explicit NaN",
            x=[r["feature"] for r in rows],
            y=[r["explicit"] for r in rows],
            marker_color="#38bdf8",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Zero-Coded Impossible Value (Sanitized to NaN)",
            x=[r["feature"] for r in rows],
            y=[r["zero_coded"] for r in rows],
            marker_color="#f59e0b",
        )
    )
    fig.update_layout(
        barmode="stack",
        title="Missing & Sanitized Data Profile in heart.csv",
        yaxis=dict(title="Row Count", gridcolor="rgba(255,255,255,0.08)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(t=65, b=40, l=45, r=20),
    )
    return fig
