"""CLI runner for IntelliGuard SHAP explainability analysis.

Usage:
    python scripts/run_shap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.explain import FraudExplainer
from src.ml.shap_visualizations import (
    _configure_style,
    generate_shap_report,
    plot_global_feature_importance,
    plot_individual_explanation,
    plot_shap_beeswarm_summary,
)


def _select_representative_cases(
    y_test: np.ndarray,
    probs_test: np.ndarray,
    threshold: float,
) -> list[dict]:
    """Select one clear TP, one clear TN, and one missed fraud (FN) from test."""
    preds = (probs_test >= threshold).astype(int)

    tp_indices = np.where((y_test == 1) & (preds == 1))[0]
    tn_indices = np.where((y_test == 0) & (preds == 0))[0]
    fn_indices = np.where((y_test == 1) & (preds == 0))[0]

    cases = []
    if len(tp_indices) > 0:
        # High-confidence true positive fraud
        best_tp = int(tp_indices[np.argmax(probs_test[tp_indices])])
        cases.append(
            {
                "key": "true_positive_fraud",
                "title": "True Positive — Detected Fraud Transaction",
                "test_index": best_tp,
                "actual_label": 1,
                "figure_name": "03_shap_individual_fraud_tp.png",
            }
        )
    if len(tn_indices) > 0:
        # Typical low-risk legitimate transaction near median probability
        tn_probs = probs_test[tn_indices]
        typical_tn = int(tn_indices[np.argmin(np.abs(tn_probs - np.median(tn_probs)))])
        cases.append(
            {
                "key": "true_negative_legit",
                "title": "True Negative — Legitimate Transaction",
                "test_index": typical_tn,
                "actual_label": 0,
                "figure_name": "04_shap_individual_legit_tn.png",
            }
        )
    if len(fn_indices) > 0:
        # Highest-probability missed fraud (borderline false negative)
        borderline_fn = int(fn_indices[np.argmax(probs_test[fn_indices])])
        cases.append(
            {
                "key": "false_negative_missed_fraud",
                "title": "False Negative — Borderline Missed Fraud Transaction",
                "test_index": borderline_fn,
                "actual_label": 1,
                "figure_name": "05_shap_individual_missed_fraud_fn.png",
            }
        )
    return cases


def main() -> int:
    _configure_style()
    out_dir = Path("docs/explainability")
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading actual trained model, metadata, preprocessor & SHAP TreeExplainer...")
    explainer = FraudExplainer()
    print(f"      Model: {explainer.model_family} ({explainer.model_run_id})")
    print(f"      Threshold: {explainer.threshold:.6f} | Features: {len(explainer.feature_names)}")

    print("[2/4] Loading untouched test split & building representative explanation sample...")
    splits = np.load("data/processed/splits_processed.npz", allow_pickle=True)
    X_test: np.ndarray = splits["X_test"]
    y_test: np.ndarray = splits["y_test"]

    rng = np.random.default_rng(42)
    fraud_idx = np.where(y_test == 1)[0]
    legit_idx = np.where(y_test == 0)[0]
    sampled_legit_idx = rng.choice(legit_idx, size=429, replace=False)
    sample_idx = np.concatenate([fraud_idx, sampled_legit_idx])
    rng.shuffle(sample_idx)
    X_sample = X_test[sample_idx]
    sample_composition = {
        "total": int(len(sample_idx)),
        "fraud": int(len(fraud_idx)),
        "legitimate": int(len(sampled_legit_idx)),
        "random_state": 42,
    }
    print(
        f"      Sample: {sample_composition['total']} test rows "
        f"(all {sample_composition['fraud']} fraud + {sample_composition['legitimate']} sampled legit)"
    )

    print("[3/4] Computing global SHAP values & verifying additivity...")
    global_summary = explainer.compute_global_importance(X_sample)
    print(
        f"      Additivity check — max |err|: {global_summary['max_additivity_abs_error']:.8f}, "
        f"mean |err|: {global_summary['mean_additivity_abs_error']:.8f}"
    )

    plot_global_feature_importance(
        global_summary=global_summary,
        output_path=figures_dir / "01_shap_global_importance.png",
    )
    plot_shap_beeswarm_summary(
        shap_matrix=global_summary["shap_matrix"],
        X_sample=X_sample,
        feature_names=explainer.feature_names,
        model_label=f"{explainer.model_family} ({explainer.model_run_id})",
        output_path=figures_dir / "02_shap_beeswarm_summary.png",
    )

    print("[4/4] Generating individual transaction explanations & report...")
    probs_test = explainer.model.predict_proba(X_test)[:, 1]
    selected_cases = _select_representative_cases(y_test, probs_test, explainer.threshold)
    rendered_cases = []
    for case in selected_cases:
        idx = case["test_index"]
        exp = explainer.explain_transaction(
            X_test[idx], top_n=12, is_preprocessed=True
        )
        plot_individual_explanation(
            explanation=exp,
            case_title=case["title"],
            actual_label=case["actual_label"],
            output_path=figures_dir / case["figure_name"],
        )
        rendered_cases.append({**case, "explanation": exp})

    # Persist JSON artifacts (excluding large numpy matrices)
    global_json = {
        k: v
        for k, v in global_summary.items()
        if k not in {"shap_matrix", "probabilities"}
    }
    global_json["sample_composition"] = sample_composition
    (out_dir / "global_feature_importance.json").write_text(
        json.dumps(global_json, indent=2), encoding="utf-8"
    )
    (out_dir / "sample_explanations.json").write_text(
        json.dumps(rendered_cases, indent=2), encoding="utf-8"
    )

    report_path = generate_shap_report(
        global_summary=global_summary,
        sample_cases=rendered_cases,
        sample_composition=sample_composition,
        output_path=out_dir / "shap_report.md",
    )

    print("\nSHAP explainability completed!")
    print(f"  Global top 5 features : {[r['feature'] for r in global_summary['features_ranked'][:5]]}")
    print(f"  Report saved          : {report_path}")
    print(f"  Global JSON           : {out_dir / 'global_feature_importance.json'}")
    print(f"  Sample JSON           : {out_dir / 'sample_explanations.json'}")
    print(f"  Figures saved         : {2 + len(rendered_cases)} in {figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
