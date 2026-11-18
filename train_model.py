"""CLI entry point for training and evaluating CardioVision AI models.

Delegates to the modular leak-free pipeline in `ml/train.py`.
"""

from ml.train import run_training_pipeline


def main() -> None:
    _, meta = run_training_pipeline(save_artifacts=True)
    print(f"Champion Model: {meta['champion_model']} (v{meta['model_version']})")
    print(meta["selection_rationale"])
    print("\nModel Comparison (Stratified 5-Fold CV & Holdout Test Set):")
    header = (
        f"{'Model':25s} | {'CV AUC':8s} | {'Test AUC':8s} | "
        f"{'Acc':7s} | {'Prec':7s} | {'Rec':7s} | {'F1':7s} | {'Brier':7s}"
    )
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


if __name__ == "__main__":
    main()
