"""Reproducible training, cross-validation, and model selection pipeline.

Compares Logistic Regression, Random Forest, Support Vector Machine, and
Gradient Boosting on the 13 leak-free clinical features from heart.csv using
a stratified 80/20 train/test split and stratified 5-fold cross-validation.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from ml.evaluate import evaluate_binary_classifier
from ml.preprocessing import (
    DEFAULT_DATA_PATH,
    REPO_ROOT,
    build_preprocessor,
    load_heart_dataset,
    load_raw_dataset,
    summarize_dataset,
)
from ml.schema import (
    CATEGORICAL_FEATURES,
    CLINICAL_FEATURES,
    EXCLUDED_COLUMNS,
    MODEL_VERSION,
    NUMERIC_FEATURES,
)

logger = logging.getLogger(__name__)

MODEL_DIR = REPO_ROOT / "ml" / "model"
CHAMPION_PIPELINE_PATH = MODEL_DIR / "champion_pipeline.joblib"
ROOT_MODEL_PATH = REPO_ROOT / "model.pkl"
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_model.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"
SHAP_BACKGROUND_PATH = MODEL_DIR / "shap_background.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5


def get_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """Return candidate scikit-learn classifiers with reproducible seeds."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=1,
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=random_state,
        ),
    }


def _evaluate_preserved_baseline(csv_path: Path) -> Dict[str, Any]:
    """Audit the preserved baseline_model.pkl to document leakage transparently."""
    if not BASELINE_MODEL_PATH.exists():
        return {"available": False}

    raw = load_raw_dataset(csv_path)
    y = (raw["num"] > 0).astype(int)
    X_raw = raw.drop(columns=["num"])
    _, X_test_raw, _, y_test_raw = train_test_split(
        X_raw, y, test_size=0.2, random_state=42
    )

    baseline_model = joblib.load(BASELINE_MODEL_PATH)
    pred = baseline_model.predict(X_test_raw)
    proba = baseline_model.predict_proba(X_test_raw)[:, 1]
    metrics = evaluate_binary_classifier(y_test_raw.to_numpy(), pred, proba)

    feat_names = list(baseline_model.named_steps["preprocessor"].get_feature_names_out())
    importances = baseline_model.named_steps["classifier"].feature_importances_
    id_idx = feat_names.index("num__id") if "num__id" in feat_names else None
    id_importance = round(float(importances[id_idx]), 4) if id_idx is not None else None

    return {
        "available": True,
        "artifact_path": "ml/model/baseline_model.pkl",
        "warning": (
            "Original baseline model included 'id' (24.3% Gini importance; "
            "corr=+0.83 with Hungary outcomes) and 'dataset' (hospital cohort). "
            "Metrics below are inflated by target leakage and NOT valid for live inference."
        ),
        "id_feature_importance": id_importance,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "brier_score": metrics["brier_score"],
    }


def _extract_model_feature_importance(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> list[dict[str, Any]]:
    """Compute global feature importances aggregated to the 13 clinical features."""
    clf = pipeline.named_steps["classifier"]
    col_transformer = pipeline.named_steps["preprocessor"].named_steps["columns"]
    transformed_names = list(col_transformer.get_feature_names_out())

    if hasattr(clf, "feature_importances_"):
        raw_weights = np.abs(np.asarray(clf.feature_importances_, dtype=float))
        method = "tree_impurity_importance"
    elif hasattr(clf, "coef_"):
        raw_weights = np.abs(np.asarray(clf.coef_, dtype=float).ravel())
        method = "abs_standardized_coefficient"
    else:
        perm = permutation_importance(
            pipeline,
            X_eval,
            y_eval,
            scoring="roc_auc",
            n_repeats=15,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        importances = np.maximum(perm.importances_mean, 0.0)
        total = float(importances.sum()) or 1.0
        ranked = sorted(
            zip(CLINICAL_FEATURES, importances),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return [
            {
                "feature": feat,
                "importance": round(float(val / total), 4),
                "raw_auc_drop": round(float(val), 4),
                "method": "permutation_importance_roc_auc",
            }
            for feat, val in ranked
        ]

    aggregated: Dict[str, float] = {feat: 0.0 for feat in CLINICAL_FEATURES}
    for t_name, weight in zip(transformed_names, raw_weights):
        if t_name.startswith("num__"):
            orig = t_name[len("num__") :]
        elif t_name.startswith("cat__"):
            rest = t_name[len("cat__") :]
            orig = next((c for c in CATEGORICAL_FEATURES if rest.startswith(f"{c}_")), rest)
        else:
            orig = t_name
        if orig in aggregated:
            aggregated[orig] += float(weight)

    total = sum(aggregated.values()) or 1.0
    ranked = sorted(aggregated.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {
            "feature": feat,
            "importance": round(val / total, 4),
            "method": method,
        }
        for feat, val in ranked
    ]


def run_training_pipeline(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    save_artifacts: bool = True,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Execute end-to-end training, CV, holdout evaluation, and artifact saving."""
    csv_path = Path(csv_path)
    X, y = load_heart_dataset(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    candidates = get_candidate_models(RANDOM_STATE)
    trained_pipelines: Dict[str, Pipeline] = {}
    models_summary: Dict[str, Dict[str, Any]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                ("classifier", estimator),
            ]
        )

        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=1,
        )

        # Fit on full training split and evaluate once on untouched stratified holdout
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_binary_classifier(y_test.to_numpy(), y_pred, y_proba)

        cv_metrics = {
            "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
            "recall_mean": round(float(np.mean(cv_res["test_recall"])), 4),
            "f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "f1_std": round(float(np.std(cv_res["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
            "train_roc_auc_mean": round(float(np.mean(cv_res["train_roc_auc"])), 4),
            "generalization_gap_auc": round(
                float(np.mean(cv_res["train_roc_auc"]) - np.mean(cv_res["test_roc_auc"])),
                4,
            ),
        }

        trained_pipelines[name] = pipe
        models_summary[name] = {
            "cv": cv_metrics,
            "test": test_metrics,
        }

    # Select champion strictly using CV ROC-AUC (tie-breaker: CV F1) to avoid test-set leakage
    champion_name = max(
        models_summary.keys(),
        key=lambda n: (
            models_summary[n]["cv"]["roc_auc_mean"],
            models_summary[n]["cv"]["f1_mean"],
        ),
    )
    champion_pipeline = trained_pipelines[champion_name]
    champ_cv = models_summary[champion_name]["cv"]
    champ_test = models_summary[champion_name]["test"]

    selection_rationale = (
        f"Selected {champion_name} based on highest Stratified {CV_SPLITS}-Fold CV ROC-AUC "
        f"({champ_cv['roc_auc_mean']:.4f} ± {champ_cv['roc_auc_std']:.4f}) on the training split "
        f"(never selecting on the holdout test set). Holdout verification: "
        f"ROC-AUC {champ_test['roc_auc']:.4f}, F1 {champ_test['f1']:.4f}, "
        f"Recall {champ_test['recall']:.4f}, Accuracy {champ_test['accuracy']:.4f}, "
        f"Brier Score {champ_test['brier_score']:.4f}."
    )

    # Compute global SHAP importance on holdout set if shap is installed
    global_shap_importance = []
    try:
        from ml.explainability import compute_global_shap_importance

        bg_sample = X_train.sample(
            n=min(100, len(X_train)), random_state=RANDOM_STATE
        ).reset_index(drop=True)
        global_shap_importance = compute_global_shap_importance(
            champion_pipeline,
            background_df=bg_sample,
            eval_df=X_test.reset_index(drop=True),
        )
    except Exception as exc:
        logger.warning("Skipping precomputed SHAP during training: %s", exc)
        bg_sample = X_train.sample(
            n=min(100, len(X_train)), random_state=RANDOM_STATE
        ).reset_index(drop=True)

    metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "champion_model": champion_name,
        "selection_criterion": f"Highest Stratified {CV_SPLITS}-Fold CV ROC-AUC (tie-breaker: CV F1)",
        "selection_rationale": selection_rationale,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
        },
        "training_config": {
            "dataset_file": csv_path.name,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "stratified_split": True,
            "cv_folds": CV_SPLITS,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "clinical_features": list(CLINICAL_FEATURES),
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "excluded_leaked_columns": list(EXCLUDED_COLUMNS),
            "zero_treated_as_missing": ["trestbps", "chol"],
        },
        "probability_calibration_note": (
            "Model probability outputs are evaluated with the Brier score and a reliability "
            "diagram on the holdout set, but are NOT clinically calibrated or medically validated."
        ),
        "dataset_summary": summarize_dataset(csv_path),
        "baseline_audit": _evaluate_preserved_baseline(csv_path),
        "models": models_summary,
        "global_feature_importance": _extract_model_feature_importance(
            champion_pipeline, X_test, y_test
        ),
        "global_shap_importance": global_shap_importance,
    }

    if save_artifacts:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(champion_pipeline, CHAMPION_PIPELINE_PATH)
        # Keep root model.pkl synchronized with the verified champion pipeline
        joblib.dump(champion_pipeline, ROOT_MODEL_PATH)
        bg_sample.to_csv(SHAP_BACKGROUND_PATH, index=False)
        with open(METADATA_PATH, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

    return champion_pipeline, metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, meta = run_training_pipeline(save_artifacts=True)
    print(f"\nChampion Model: {meta['champion_model']} (v{meta['model_version']})")
    print(meta["selection_rationale"])
    print("\nModel Comparison (Holdout Test Set):")
    header = f"{'Model':25s} | {'CV AUC':8s} | {'Test AUC':8s} | {'Acc':7s} | {'Prec':7s} | {'Rec':7s} | {'F1':7s} | {'Brier':7s}"
    print(header)
    print("-" * len(header))
    for name, info in meta["models"].items():
        cv = info["cv"]
        t = info["test"]
        print(
            f"{name:25s} | {cv['roc_auc_mean']:8.4f} | {t['roc_auc']:8.4f} | "
            f"{t['accuracy']:7.4f} | {t['precision']:7.4f} | {t['recall']:7.4f} | "
            f"{t['f1']:7.4f} | {t['brier_score']:7.4f}"
        )
    print(f"\nSaved champion pipeline to: {CHAMPION_PIPELINE_PATH}")
    print(f"Updated root artifact at:   {ROOT_MODEL_PATH}")
    print(f"Saved metadata to:          {METADATA_PATH}")
