"""CLI runner for IntelliGuard model training, evaluation, and selection.

Usage:
    python scripts/run_training.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.report import save_model_comparison_report, save_results_json
from src.ml.train import (
    load_training_artifacts,
    save_model_artifacts,
    select_best_model,
    train_and_evaluate_isolation_forest,
    train_and_evaluate_supervised,
)
from src.ml.visualizations import generate_all_modeling_charts


def main() -> int:
    print("[1/5] Loading consistent stratified splits & imbalance artifacts...")
    data = load_training_artifacts()
    print(
        f"      Train: {len(data['y_train']):,} ({int(data['y_train'].sum())} fraud) | "
        f"Val: {len(data['y_val']):,} ({int(data['y_val'].sum())} fraud) | "
        f"Test: {len(data['y_test']):,} ({int(data['y_test'].sum())} fraud)"
    )
    print(f"      Train-only SMOTE (0.1): {len(data['y_train_smote']):,} ({int(data['y_train_smote'].sum())} fraud)")

    print("[2/5] Training Logistic Regression, Random Forest, and XGBoost (unweighted / class_weight / SMOTE 0.1)...")
    results, fitted_models, probs_bundle = train_and_evaluate_supervised(data, random_state=42)

    print("[3/5] Evaluating Isolation Forest separately (unsupervised anomaly detection)...")
    iso_result, iso_model, _, iso_test_scores = train_and_evaluate_isolation_forest(data, random_state=42)

    print("[4/5] Selecting best model on validation metrics & saving Joblib artifacts...")
    selection = select_best_model(results)
    saved_artifacts = save_model_artifacts(
        selection=selection,
        fitted_models=fitted_models,
        iso_model=iso_model,
        feature_names=data["feature_names"],
    )

    print("[5/5] Generating Precision-Recall curves, confusion matrices & report...")
    figures = generate_all_modeling_charts(
        y_val=data["y_val"],
        y_test=data["y_test"],
        results=results,
        selection=selection,
        probs_bundle=probs_bundle,
        iso_result=iso_result,
        iso_test_scores=iso_test_scores,
    )

    json_path = save_results_json(
        {
            "selection": {
                "winner_run_id": selection["winner_run_id"],
                "validation_ranking": selection["validation_ranking"],
                "selection_criteria": selection["selection_criteria"],
            },
            "supervised_results": results,
            "isolation_forest_separate": iso_result,
            "saved_artifacts": {k: v.as_posix() for k, v in saved_artifacts.items()},
        }
    )
    report_path = save_model_comparison_report(
        results=results,
        selection=selection,
        iso_result=iso_result,
        saved_artifacts=saved_artifacts,
    )

    winner = selection["winner"]
    w_t = winner["test_tuned"]
    w_cm = w_t["confusion_matrix"]
    print("\nTraining & comparison completed!")
    print(f"  Winner (selected on val)  : {winner['run_id']} ({winner['model_family']}, {winner['strategy']})")
    print(f"  Val-tuned threshold       : {winner['tuned_threshold']:.6f}")
    print(
        f"  Untouched test metrics    : PR-AUC={w_t['pr_auc']:.4f} | ROC-AUC={w_t['roc_auc']:.4f} | "
        f"P={w_t['precision']:.4f} | R={w_t['recall']:.4f} | F1={w_t['f1']:.4f} | "
        f"TP={w_cm['tp']}, FP={w_cm['fp']}, FN={w_cm['fn']}"
    )
    print(f"  Isolation Forest (sep.)   : Test PR-AUC={iso_result['test_native']['pr_auc']:.4f}")
    print(f"  Best model artifact       : {saved_artifacts['best_model']}")
    print(f"  Metadata JSON             : {saved_artifacts['best_metadata']}")
    print(f"  Isolation Forest artifact : {saved_artifacts['isolation_forest']}")
    print(f"  Report                    : {report_path}")
    print(f"  Results JSON              : {json_path}")
    print(f"  Figures generated         : {len(figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
