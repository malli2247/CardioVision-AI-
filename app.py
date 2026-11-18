"""CardioVision AI — Educational Heart Disease Risk & Explainable AI Dashboard."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from components.api_client import get_configured_api_url, run_prediction
from components.charts import (
    plot_cp_disease_rate,
    plot_missing_profile,
    plot_patient_vs_cohort,
    plot_probability_breakdown,
    plot_risk_gauge,
    plot_target_by_age,
)
from components.styles import inject_theme
from ml.evaluate import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curves,
)
from ml.explainability import plot_global_shap_importance, plot_local_shap_explanation
from ml.inference import EDUCATIONAL_DISCLAIMER, CardioVisionPredictor
from ml.preprocessing import DEFAULT_DATA_PATH, REPO_ROOT, load_raw_dataset
from ml.reporting import generate_json_report, generate_text_report
from ml.schema import (
    CLINICAL_FEATURES,
    FEATURE_SPECS,
    NUMERIC_FEATURES,
    validate_patient_input,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

st.set_page_config(
    page_title="CardioVision AI — Heart Risk & XAI Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()


# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading verified ML pipeline...")
def load_predictor() -> CardioVisionPredictor:
    predictor = CardioVisionPredictor()
    _ = predictor.pipeline
    return predictor


@st.cache_resource(show_spinner="Preparing SHAP explainer (first run only — may take ~5 s)...")
def load_shap_explainer(_predictor: CardioVisionPredictor):
    """Warm up and cache the SHAP explainer at startup to avoid per-request latency."""
    from ml.explainability import get_shap_explainer

    if _predictor.background_df is None or _predictor.pipeline is None:
        return None
    try:
        return get_shap_explainer(_predictor.pipeline, _predictor.background_df)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_dataset_and_medians() -> tuple[pd.DataFrame, Dict[str, float]]:
    df = load_raw_dataset(DEFAULT_DATA_PATH)
    clean = df.copy()
    for col in ("trestbps", "chol"):
        clean.loc[clean[col] <= 0, col] = pd.NA
    medians = {col: float(clean[col].median(skipna=True)) for col in NUMERIC_FEATURES}
    return df, medians


try:
    predictor = load_predictor()
    metadata = predictor.metadata
    raw_df, dataset_medians = load_dataset_and_medians()
    # Warm up SHAP explainer at startup so the first "Analyze" click is fast.
    load_shap_explainer(predictor)
except Exception as exc:
    st.error(
        "Failed to initialize CardioVision AI artifacts. "
        "Please run `python train_model.py` to build the model pipeline."
    )
    st.exception(exc)
    st.stop()


champion_name = metadata.get("champion_model", "Unknown")
model_version = metadata.get("model_version", "2.0.0")
champ_metrics = metadata.get("models", {}).get(champion_name, {})
champ_test = champ_metrics.get("test", {})
champ_cv = champ_metrics.get("cv", {})
dataset_summary = metadata.get("dataset_summary", {})
api_url = get_configured_api_url()


# ---------------------------------------------------------------------------
# Sidebar Navigation & Verified System Metadata
# ---------------------------------------------------------------------------
with st.sidebar:
    logo_path = REPO_ROOT / "assets" / "logo.png"
    if logo_path.exists():
        st.image(str(logo_path), width=110)

    st.title("❤️ CardioVision AI")
    st.caption(f"Model v{model_version} · Educational ML Demo")

    st.markdown("---")
    page = st.radio(
        "Navigation",
        options=[
            "Overview",
            "Heart Risk Assessment",
            "Model Performance",
            "Explainable AI",
            "About",
        ],
        index=1,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Active Pipeline**")
    st.write(f"• Model: **{champion_name}**")
    if champ_test:
        st.write(f"• Holdout ROC-AUC: **{champ_test.get('roc_auc', 0):.3f}**")
        st.write(f"• Holdout F1: **{champ_test.get('f1', 0):.3f}**")
    st.write(f"• Features: **{len(CLINICAL_FEATURES)} clinical**")
    st.write(
        f"• Mode: **{'FastAPI Backend' if api_url else 'In-Process Pipeline'}**"
    )

    st.markdown("---")
    st.warning(
        "Educational demonstration only. Not clinically validated or intended for medical diagnosis."
    )


# ---------------------------------------------------------------------------
# Shared Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1 class="hero-title">❤️ CardioVision AI</h1>
        <p class="hero-subtitle">
            Reproducible Heart Disease Risk Modeling, Cross-Validated Model Selection, and SHAP Explainability
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="disclaimer-banner"><strong>Educational Notice:</strong> {EDUCATIONAL_DISCLAIMER}</div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.subheader("System Snapshot (Verified Artifacts)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Champion Model", champion_name)
    c2.metric(
        "Holdout ROC-AUC",
        f"{champ_test.get('roc_auc', 0.0):.3f}",
        help="Stratified 20% holdout set (n=184), strictly leak-free.",
    )
    c3.metric(
        "Stratified 5-Fold CV AUC",
        f"{champ_cv.get('roc_auc_mean', 0.0):.3f} ± {champ_cv.get('roc_auc_std', 0.0):.3f}",
    )
    c4.metric(
        "UCI Dataset Records",
        f"{dataset_summary.get('n_rows', len(raw_df)):,}",
        delta=f"{len(CLINICAL_FEATURES)} clinical features",
        delta_color="off",
    )

    st.markdown("---")
    st.subheader("Dataset Exploratory Analytics (`heart.csv`)")
    target_dist = dataset_summary.get("target_distribution", {})
    m1, m2, m3 = st.columns(3)
    m1.metric("No Disease (num = 0)", target_dist.get("no_disease_0", "N/A"))
    m2.metric("Heart Disease (num > 0)", target_dist.get("heart_disease_1", "N/A"))
    m3.metric("Positive Class Share", f"{target_dist.get('positive_rate_pct', 0.0):.1f}%")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_target_by_age(raw_df), width="stretch")
    with col_right:
        st.plotly_chart(plot_cp_disease_rate(raw_df), width="stretch")

    missing_summary = dataset_summary.get("missing_values", {})
    if missing_summary:
        st.plotly_chart(plot_missing_profile(missing_summary), width="stretch")
        st.caption(
            "Note: In `heart.csv`, 172 rows record `chol = 0` and 1 row records `trestbps = 0`. "
            "Our `ClinicalValueSanitizer` converts these impossible zeros to `NaN` inside the "
            "scikit-learn Pipeline before training-fold median imputation."
        )


# ---------------------------------------------------------------------------
# PAGE 2: HEART RISK ASSESSMENT
# ---------------------------------------------------------------------------
def render_assessment() -> None:
    st.subheader("Clinical Parameter Intake (13 Features)")
    st.caption(
        "All inputs are validated against the canonical schema used during training. "
        "Excluded cohort metadata (`id`, `dataset`) is never used for prediction."
    )

    with st.form("patient_assessment_form", clear_on_submit=False):
        col_left, col_right = st.columns(2, gap="large")

        with col_left:
            st.markdown("#### Demographics & Symptoms")
            age = st.number_input(
                "Age (years)",
                min_value=int(FEATURE_SPECS["age"].min_value),
                max_value=int(FEATURE_SPECS["age"].max_value),
                value=int(FEATURE_SPECS["age"].default),
                step=1,
                help=FEATURE_SPECS["age"].description,
            )
            sex = st.selectbox(
                "Sex",
                options=list(FEATURE_SPECS["sex"].choices),
                index=0,
                help=FEATURE_SPECS["sex"].description,
            )
            cp = st.selectbox(
                "Chest Pain Type",
                options=list(FEATURE_SPECS["cp"].choices),
                index=2,
                help=FEATURE_SPECS["cp"].description,
            )
            trestbps = st.slider(
                "Resting Blood Pressure (mm Hg)",
                min_value=int(FEATURE_SPECS["trestbps"].min_value),
                max_value=int(FEATURE_SPECS["trestbps"].max_value),
                value=int(FEATURE_SPECS["trestbps"].default),
                help=FEATURE_SPECS["trestbps"].description,
            )
            chol = st.slider(
                "Serum Cholesterol (mg/dL)",
                min_value=int(FEATURE_SPECS["chol"].min_value),
                max_value=int(FEATURE_SPECS["chol"].max_value),
                value=int(FEATURE_SPECS["chol"].default),
                help=FEATURE_SPECS["chol"].description,
            )
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL",
                options=["False", "True"],
                index=0,
                help=FEATURE_SPECS["fbs"].description,
            )

        with col_right:
            st.markdown("#### Cardiac Stress & Diagnostic Measurements")
            restecg = st.selectbox(
                "Resting ECG Result",
                options=list(FEATURE_SPECS["restecg"].choices),
                index=0,
                help=FEATURE_SPECS["restecg"].description,
            )
            thalch = st.slider(
                "Maximum Heart Rate Achieved (bpm)",
                min_value=int(FEATURE_SPECS["thalch"].min_value),
                max_value=int(FEATURE_SPECS["thalch"].max_value),
                value=int(FEATURE_SPECS["thalch"].default),
                help=FEATURE_SPECS["thalch"].description,
            )
            exang = st.selectbox(
                "Exercise-Induced Angina",
                options=["False", "True"],
                index=0,
                help=FEATURE_SPECS["exang"].description,
            )
            oldpeak = st.slider(
                "ST Depression — Oldpeak (mm)",
                min_value=float(FEATURE_SPECS["oldpeak"].min_value),
                max_value=float(FEATURE_SPECS["oldpeak"].max_value),
                value=float(FEATURE_SPECS["oldpeak"].default),
                step=0.1,
                help=FEATURE_SPECS["oldpeak"].description,
            )
            slope = st.selectbox(
                "ST Segment Slope",
                options=list(FEATURE_SPECS["slope"].choices),
                index=1,
                help=FEATURE_SPECS["slope"].description,
            )
            ca = st.slider(
                "Major Vessels Colored by Fluoroscopy (0–3)",
                min_value=0,
                max_value=3,
                value=0,
                step=1,
                help=FEATURE_SPECS["ca"].description,
            )
            thal = st.selectbox(
                "Thalassemia Stress Test",
                options=list(FEATURE_SPECS["thal"].choices),
                index=0,
                help=FEATURE_SPECS["thal"].description,
            )

        include_shap = st.checkbox(
            "Compute individual SHAP feature contributions for this prediction",
            value=True,
        )

        submitted = st.form_submit_button(
            "❤️ Analyze Heart Risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        raw_payload = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": float(trestbps),
            "chol": float(chol),
            "fbs": fbs,
            "restecg": restecg,
            "thalch": float(thalch),
            "exang": exang,
            "oldpeak": float(oldpeak),
            "slope": slope,
            "ca": float(ca),
            "thal": thal,
        }

        _, validation_errors = validate_patient_input(raw_payload, allow_missing=False)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
        else:
            with st.spinner("Running leak-free ML pipeline and SHAP attribution..."):
                try:
                    result, exec_mode = run_prediction(
                        raw_payload,
                        local_predictor=predictor,
                        include_explanation=include_shap,
                    )
                    st.session_state["assessment_result"] = result
                    st.session_state["execution_mode"] = exec_mode
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    # Only display assessment results AFTER a prediction has been performed
    result: Dict[str, Any] | None = st.session_state.get("assessment_result")
    if result is None:
        st.info(
            "Complete the clinical parameter form above and click **Analyze Heart Risk** "
            "to generate an educational risk estimate, SHAP explanation, and downloadable report."
        )
        return

    st.markdown("---")
    st.subheader("Educational Risk Assessment Output")
    exec_mode = st.session_state.get("execution_mode", "Local In-Process Pipeline")
    st.caption(
        f"Generated: {result['generated_at_utc']} · Model: {result['model_name']} "
        f"(v{result['model_version']}) · Engine: {exec_mode}"
    )

    disease_prob = float(result["disease_probability_pct"])
    no_disease_prob = float(result["no_disease_probability_pct"])
    risk_band = result["risk_band"]

    top_left, top_right = st.columns([1.05, 1.0], gap="large")
    with top_left:
        if disease_prob >= 65.0:
            badge_cls = "risk-badge-high"
            icon = "⚠️"
        elif disease_prob >= 35.0:
            badge_cls = "risk-badge-moderate"
            icon = "🟠"
        else:
            badge_cls = "risk-badge-low"
            icon = "✅"

        st.markdown(
            f"""
            <div class="{badge_cls}">
                <h3 style="margin-top:0;">{icon} {risk_band}</h3>
                <p style="margin-bottom:0.4rem;">
                    <strong>Classification Pattern:</strong> {result['prediction_label']}<br>
                    <strong>Model Disease Score:</strong> {disease_prob:.2f}%
                    <em>(uncalibrated model probability)</em><br>
                    <strong>No-Disease Score:</strong> {no_disease_prob:.2f}%
                </p>
                <p style="font-size:0.85rem;opacity:0.9;margin-bottom:0;">
                    This output reflects statistical patterns learned from the UCI Heart Disease dataset
                    and is not a medical diagnosis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown("#### General Educational Next Steps")
        if result["prediction"] == 1:
            st.markdown(
                "- Discuss any concerning cardiovascular symptoms or test findings with a licensed clinician or cardiologist.\n"
                "- Review blood pressure, cholesterol, blood sugar, and exercise tolerance during a formal medical visit.\n"
                "- Do not start, stop, or alter medications based on an educational software tool."
            )
        else:
            st.markdown(
                "- Continue routine preventive checkups with a healthcare provider.\n"
                "- Maintain heart-healthy nutrition, regular physical activity, and periodic blood pressure/lipid monitoring.\n"
                "- Seek medical care promptly if you ever experience chest discomfort, shortness of breath, or unexplained fatigue."
            )

    with top_right:
        st.plotly_chart(plot_risk_gauge(disease_prob), width="stretch")

    # Visual analytics row
    st.markdown("---")
    v1, v2 = st.columns(2, gap="large")
    with v1:
        st.plotly_chart(
            plot_patient_vs_cohort(result["inputs"], dataset_medians),
            width="stretch",
        )
    with v2:
        st.plotly_chart(
            plot_probability_breakdown(disease_prob, no_disease_prob),
            width="stretch",
        )

    # Local Explainable AI section right alongside the prediction
    explanation = result.get("explanation")
    if explanation:
        st.markdown("---")
        st.subheader("Why Did the Model Produce This Estimate? (Local SHAP)")
        st.caption(explanation["disclaimer"])
        st.plotly_chart(plot_local_shap_explanation(explanation), width="stretch")

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.markdown("**Top Factors Pushing Risk Score Higher**")
            if explanation["top_increasing"]:
                for item in explanation["top_increasing"]:
                    st.write(
                        f"• **{item['label']}** (`{item['input_value']}`): `{item['shap_value']:+.4f}`"
                    )
            else:
                st.write("None among top contributors.")
        with exp_col2:
            st.markdown("**Top Factors Pushing Risk Score Lower**")
            if explanation["top_decreasing"]:
                for item in explanation["top_decreasing"]:
                    st.write(
                        f"• **{item['label']}** (`{item['input_value']}`): `{item['shap_value']:+.4f}`"
                    )
            else:
                st.write("None among top contributors.")

    # Full Patient Parameter Summary
    st.markdown("---")
    st.subheader("Submitted Parameter Summary")
    summary_rows = []
    for feat in CLINICAL_FEATURES:
        spec = FEATURE_SPECS[feat]
        val = result["inputs"].get(feat)
        summary_rows.append(
            {
                "Feature": spec.label,
                "Schema Key": feat,
                "Submitted Value": str(val),
                "Unit": spec.unit or "—",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    # Downloadable Reports (TXT + JSON)
    st.markdown("---")
    st.subheader("Download Assessment Report")
    d1, d2, d3 = st.columns([1, 1, 1])
    with d1:
        st.download_button(
            label="📄 Download Text Report (.txt)",
            data=generate_text_report(result),
            file_name="CardioVision_AI_Report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="🧾 Download Structured Report (.json)",
            data=generate_json_report(result),
            file_name="CardioVision_AI_Report.json",
            mime="application/json",
            width="stretch",
        )
    with d3:
        if st.button("🔄 Clear Current Result", width="stretch"):
            st.session_state.pop("assessment_result", None)
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
def render_model_performance() -> None:
    st.subheader("Model Comparison & Verified Evaluation Metrics")
    models_summary = metadata.get("models", {})
    if not models_summary:
        st.warning("No model evaluation metadata found. Run `python train_model.py`.")
        return

    st.info(metadata.get("selection_rationale", ""))

    # Metrics comparison table
    table_rows = []
    for name, info in models_summary.items():
        cv = info["cv"]
        t = info["test"]
        table_rows.append(
            {
                "Model": f"★ {name}" if name == champion_name else name,
                "CV ROC-AUC": f"{cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}",
                "Holdout ROC-AUC": round(t["roc_auc"], 4),
                "Accuracy": round(t["accuracy"], 4),
                "Precision": round(t["precision"], 4),
                "Recall": round(t["recall"], 4),
                "F1-Score": round(t["f1"], 4),
                "Specificity": round(t["specificity"], 4),
                "Brier Score": round(t["brier_score"], 4),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.plotly_chart(plot_model_comparison(models_summary), width="stretch")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(plot_roc_curves(models_summary), width="stretch")
    with c2:
        selected_cm_model = st.selectbox(
            "Inspect Confusion Matrix for Model:",
            options=list(models_summary.keys()),
            index=list(models_summary.keys()).index(champion_name),
        )
        cm = models_summary[selected_cm_model]["test"]["confusion_matrix"]
        st.plotly_chart(plot_confusion_matrix(cm, selected_cm_model), width="stretch")

    st.markdown("---")
    cal_col, rep_col = st.columns(2, gap="large")
    with cal_col:
        st.plotly_chart(
            plot_calibration_curve(models_summary, champion_name),
            width="stretch",
        )
        st.caption(metadata.get("probability_calibration_note", ""))

    with rep_col:
        st.markdown(f"#### Classification Report — {champion_name} (Holdout Set)")
        cr_dict = models_summary[champion_name]["test"]["classification_report"]
        cr_df = pd.DataFrame(cr_dict).T
        st.dataframe(cr_df.round(4), width="stretch")

    # Transparent Baseline Leakage Audit
    baseline_audit = metadata.get("baseline_audit", {})
    if baseline_audit.get("available"):
        with st.expander("🔍 Baseline Model Leakage Audit (`ml/model/baseline_model.pkl`)"):
            st.warning(baseline_audit.get("warning", ""))
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Leaked Baseline Acc", f"{baseline_audit['accuracy']*100:.2f}%")
            b2.metric("Leaked Baseline AUC", f"{baseline_audit['roc_auc']:.4f}")
            b3.metric(
                "`id` Feature Importance",
                f"{(baseline_audit.get('id_feature_importance') or 0)*100:.2f}%",
            )
            b4.metric("Clean Champion AUC", f"{champ_test.get('roc_auc', 0):.4f}")
            st.markdown(
                "Removing `id` and `dataset` lowered apparent accuracy from the leaked `87.50%` "
                "to a genuine, leak-free holdout accuracy of "
                f"`{champ_test.get('accuracy', 0)*100:.2f}%` (ROC-AUC `{champ_test.get('roc_auc', 0):.4f}`). "
                "This is an intentional, essential fix because `id` does not exist for new patients."
            )


# ---------------------------------------------------------------------------
# PAGE 4: EXPLAINABLE AI
# ---------------------------------------------------------------------------
def render_explainable_ai() -> None:
    st.subheader("Explainable AI (SHAP & Permutation Importance)")
    st.warning(
        "**Important Distinction:** Explainable AI shows how this statistical model weighted "
        "each input feature relative to the UCI training cohort. Feature attributions are "
        "model debugging and transparency tools — they are **not** clinical causal explanations "
        "or medical conclusions."
    )

    global_shap = metadata.get("global_shap_importance", [])
    if global_shap:
        st.plotly_chart(plot_global_shap_importance(global_shap), width="stretch")
        with st.expander("View Global SHAP Importance Table"):
            st.dataframe(pd.DataFrame(global_shap), width="stretch", hide_index=True)
    else:
        st.info("Global SHAP values are not present in metadata. Run `python train_model.py`.")

    perm_imp = metadata.get("global_feature_importance", [])
    if perm_imp:
        st.markdown("#### Secondary Verification: Holdout Permutation Importance (ROC-AUC)")
        st.dataframe(pd.DataFrame(perm_imp), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Individual Prediction Explanation")
    result = st.session_state.get("assessment_result")
    if result and result.get("explanation"):
        st.caption(
            f"Showing local SHAP explanation for the most recent assessment "
            f"({result['generated_at_utc']} · Risk Score: {result['disease_probability_pct']:.2f}%)."
        )
        st.plotly_chart(plot_local_shap_explanation(result["explanation"]), width="stretch")
    else:
        st.info(
            "No individual prediction has been run in this session yet. "
            "Navigate to **Heart Risk Assessment** and submit parameters to inspect "
            "a live per-patient SHAP breakdown."
        )


# ---------------------------------------------------------------------------
# PAGE 5: ABOUT
# ---------------------------------------------------------------------------
def render_about() -> None:
    st.subheader("About CardioVision AI")
    st.markdown(
        f"""
        **CardioVision AI (v{model_version})** is an educational machine learning dashboard and
        optional FastAPI inference service built on the public **UCI Heart Disease Dataset**
        (`heart.csv`, 920 records across Cleveland, Hungary, Switzerland, and VA Long Beach cohorts).

        ### Architecture Highlights
        - **Leak-Free Scikit-Learn Pipeline (`ml/preprocessing.py`):** Drops `id` and `dataset`,
          converts physiologically impossible zeros (`chol <= 0`, `trestbps <= 0`) to `NaN`,
          imputes missing numeric/categorical values strictly on training folds, standardizes
          numeric variables, and one-hot encodes categoricals.
        - **Reproducible Model Selection (`ml/train.py`):** Evaluates Logistic Regression,
          Random Forest, Support Vector Machine, and Gradient Boosting using Stratified 5-Fold
          Cross-Validation and an untouched 20% stratified holdout set.
        - **Explainable AI (`ml/explainability.py`):** Computes global and per-prediction SHAP
          attributions aggregated cleanly back to the 13 clinical features via Shapley additivity.
        - **Deployment-Safe Hybrid Serving:** Runs directly in-process by default (preserving
          zero-config Streamlit Community Cloud deployment) and seamlessly connects to the
          optional FastAPI backend (`backend/main.py`) when `CARDIOVISION_API_URL` is configured.
        - **Privacy-Safe Logging:** Application logs record only aggregate status and output
          scores—never raw patient feature values.
        """
    )

    st.markdown("### Clinical Feature Glossary")
    glossary = [
        {
            "Schema Key": k,
            "Label": spec.label,
            "Type": spec.kind,
            "Valid Range / Options": (
                f"{spec.min_value} to {spec.max_value} {spec.unit}".strip()
                if spec.kind == "numeric"
                else ", ".join(spec.choices or [])
            ),
            "Description": spec.description,
        }
        for k, spec in FEATURE_SPECS.items()
    ]
    st.dataframe(pd.DataFrame(glossary), width="stretch", hide_index=True)

    st.markdown("---")
    st.caption(
        "CardioVision AI · Original repository by Boya Mallikarjuna · MIT License · "
        "For educational and portfolio demonstration purposes only."
    )


# ---------------------------------------------------------------------------
# Route Dispatch
# ---------------------------------------------------------------------------
if page == "Overview":
    render_overview()
elif page == "Heart Risk Assessment":
    render_assessment()
elif page == "Model Performance":
    render_model_performance()
elif page == "Explainable AI":
    render_explainable_ai()
else:
    render_about()
