# ❤️ CardioVision AI

<p align="center">
  <img src="assets/banner.png" alt="CardioVision AI Banner" width="100%">
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=for-the-badge&logo=streamlit)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-orange?style=for-the-badge&logo=scikitlearn)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</p>

## 🩺 Overview

**CardioVision AI (v2.0.0)** is an end-to-end, reproducible **Heart Disease Risk Prediction & Explainable AI** application built on the public **UCI Heart Disease Dataset** (`heart.csv`, 920 records).

It features a leak-free Scikit-Learn preprocessing and cross-validated model selection pipeline, global and per-prediction **SHAP explainability**, a multi-page interactive **Streamlit** dashboard, an optional **FastAPI** REST inference service with Pydantic v2 validation, automated **pytest** coverage, Docker deployment, and GitHub Actions CI.

> **Important Medical Disclaimer:** CardioVision AI is strictly an **educational machine learning demonstration**. Model probability outputs are **not** clinically calibrated, medically validated, or a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for clinical evaluation.

---

## ✨ Key Engineering Features

- **Leak-Free ML Pipeline (`ml/preprocessing.py`):** Excludes leaked cohort metadata (`id`, `dataset`), converts physiologically impossible zeros (`chol <= 0`: 172 rows, `trestbps <= 0`: 1 row) to `NaN` inside a custom sklearn transformer, and fits median/mode imputation, standardization, and one-hot encoding strictly on training folds.
- **Reproducible Model Comparison (`ml/train.py`):** Evaluates **Logistic Regression**, **Random Forest**, **Support Vector Machine (RBF)**, and **Gradient Boosting** using Stratified 5-Fold Cross-Validation and a held-out Stratified 20% test set (`random_state=42`). Champion selection uses CV ROC-AUC strictly on the training split (never selecting on the test set).
- **Explainable AI (`ml/explainability.py`):** Computes global and per-prediction SHAP attributions aggregated back to the 13 canonical clinical features via Shapley additivity, plus holdout permutation importance verification.
- **Interactive 5-Page Dashboard (`app.py`):** `Overview`, `Heart Risk Assessment`, `Model Performance`, `Explainable AI`, and `About`, with session-state persistence, input validation, calibration reliability diagrams, and downloadable `.txt` + `.json` timestamped reports.
- **Deployment-Safe Hybrid Backend (`backend/`):** Runs directly in-process by default (preserving zero-config **Streamlit Community Cloud** deployment) and automatically switches to the FastAPI REST backend (`/predict`, `/health`, `/model-info`, `/model-metrics`) when `CARDIOVISION_API_URL` is configured.
- **Privacy-Safe Logging & Testing (`tests/`):** Never logs raw patient health inputs; verified with 26 automated `pytest` tests covering data loading, preprocessing, validation, SHAP, reports, FastAPI endpoints, and Streamlit UI flows.

---

## 📊 Verified Model Comparison (Leak-Free 13 Clinical Features)

Trained on `heart.csv` (736 stratified training samples, 184 stratified holdout samples, `random_state=42`):

| Model | Stratified 5-Fold CV ROC-AUC | Holdout ROC-AUC | Holdout Accuracy | Holdout Precision | Holdout Recall | Holdout F1 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **★ Support Vector Machine (Champion)** | **0.8858 ± 0.0212** | **0.8975** | **81.52%** | 80.36% | **88.24%** | **84.11%** | 0.1252 |
| Logistic Regression | 0.8797 ± 0.0230 | 0.8895 | 80.98% | **81.90%** | 84.31% | 83.09% | 0.1333 |
| Random Forest | 0.8775 ± 0.0178 | 0.9122 | 81.52% | 81.48% | 86.27% | 83.81% | 0.1232 |
| Gradient Boosting | 0.8722 ± 0.0168 | 0.9064 | 81.52% | 80.36% | 88.24% | 84.11% | **0.1224** |

> **Why did accuracy change from the original 87.5% baseline?**
> An audit of the preserved original model (`ml/model/baseline_model.pkl`) revealed severe target leakage: `id` was included as a numeric feature and received **24.33% of total feature importance** because the Hungary subset (`n=293`) is ordered by outcome (`corr(id, target) = +0.8323`) and `id` monotonically encodes hospital cohort prevalence (`36.2%` to `93.5%`). Removing `id` and `dataset` and sanitizing 172 zero-coded cholesterol entries yields genuine, leak-free clinical generalization.

---

## 📂 Project Architecture

```text
CardioVision-AI/
├── app.py                          # Multi-page Streamlit dashboard
├── train_model.py                  # CLI entry point for reproducible training
├── heart.csv                       # UCI Heart Disease dataset (920 rows)
├── model.pkl                       # Synchronized champion sklearn Pipeline
├── ml/
│   ├── schema.py                   # Canonical 13-feature schema & validation
│   ├── preprocessing.py            # ClinicalValueSanitizer & ColumnTransformer
│   ├── train.py                    # Stratified CV, model comparison & versioning
│   ├── evaluate.py                 # Metrics, calibration & Plotly charts
│   ├── explainability.py           # Global & per-prediction SHAP module
│   ├── inference.py                # Shared predictor service (local & API)
│   ├── reporting.py                # Downloadable TXT & JSON report builders
│   └── model/
│       ├── champion_pipeline.joblib
│       ├── baseline_model.pkl      # Preserved original model for leakage audit
│       ├── metadata.json           # Verified metrics, config & SHAP values
│       └── shap_background.csv     # Training-only SHAP background sample
├── backend/
│   ├── main.py                     # FastAPI app factory & CORS config
│   ├── schemas/prediction.py       # Pydantic v2 request/response models
│   ├── services/predictor.py       # Cached predictor singleton
│   └── routes/predictions.py       # /health, /model-info, /model-metrics, /predict
├── components/
│   ├── styles.py                   # Responsive dark healthcare CSS theme
│   ├── charts.py                   # Patient & dataset Plotly visualizations
│   └── api_client.py               # Hybrid FastAPI / in-process client
├── tests/
│   ├── test_ml_pipeline.py         # Data, preprocessing, validation & SHAP tests
│   ├── test_reporting.py           # Report generation tests
│   ├── test_api.py                 # FastAPI TestClient endpoint tests
│   └── test_streamlit_app.py       # Streamlit AppTest end-to-end UI tests
├── .github/workflows/ci.yml        # GitHub Actions CI pipeline
├── Dockerfile                      # Non-root production container
├── docker-compose.yml              # Decoupled FastAPI + Streamlit stack
├── requirements.txt                # Runtime dependencies
├── requirements-dev.txt            # Runtime + pytest/httpx dev dependencies
├── .env.example                    # Optional environment variable template
├── assets/                         # Logo and banner
└── screenshots/                    # Dashboard screenshots
```

---

## ⚙️ Local Setup & Run Commands

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/malli2247/CardioVision-AI.git
cd CardioVision-AI
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies

```bash
pip install -r requirements-dev.txt
```

### 3. Reproduce the ML Training Pipeline (Optional — artifacts included)

```bash
python train_model.py
```

### 4. Run the Streamlit Dashboard (Standalone Mode — Default)

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 5. Run with Optional FastAPI Backend (Decoupled Mode)

Terminal 1 — Start FastAPI:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

Terminal 2 — Start Streamlit connected to FastAPI:
- **Windows (PowerShell):**
  ```powershell
  $env:CARDIOVISION_API_URL="http://localhost:8000"
  streamlit run app.py
  ```
- **macOS / Linux:**
  ```bash
  CARDIOVISION_API_URL=http://localhost:8000 streamlit run app.py
  ```

### 6. Run Automated Tests

```bash
pytest -v
```

---

## 🐳 Deployment Instructions

### Option A: Streamlit Community Cloud (Zero-Config)

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, set the main file path to `app.py` and Python version to `3.10`.
3. Leave `CARDIOVISION_API_URL` unset so `app.py` uses the in-process `CardioVisionPredictor` directly with `ml/model/champion_pipeline.joblib` and `ml/model/metadata.json`.

### Option B: Docker Compose (FastAPI + Streamlit)

```bash
docker compose up --build
```

- Streamlit Dashboard: `http://localhost:8501`
- FastAPI REST API: `http://localhost:8000` (Swagger UI: `http://localhost:8000/docs`)

### REST API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Service liveness and loaded model status |
| `GET` | `/model-info` | Champion model metadata, schema, selection rationale, global SHAP |
| `GET` | `/model-metrics` | Verified CV/holdout metrics for all 4 models & baseline leakage audit |
| `POST` | `/predict` | Pydantic-validated risk score & optional per-patient SHAP explanation |

---

## 📸 Existing Repository Screenshots

<details>
<summary>View original dashboard screenshots</summary>

![Dashboard](screenshots/dashboard.png)
![Patient Info](screenshots/patient_info.png)
![Risk Meter](screenshots/risk_meter.png)
![Summary](screenshots/summary.png)

</details>

---

## 👨‍💻 Author & License

- **Author:** Boya Mallikarjuna ([GitHub](https://github.com/malli2247) · [LinkedIn](https://www.linkedin.com/in/mallikarjuna-boya))
- **License:** [MIT License](LICENSE)
