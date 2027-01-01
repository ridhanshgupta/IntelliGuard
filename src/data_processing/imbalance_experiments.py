"""Separate class-imbalance experiments: Class Weights vs. Train-Only SMOTE.

Critical invariant
------------------
SMOTE is applied **strictly** to the already-preprocessed training split
(``X_train``, ``y_train``). Validation and test splits are never resampled and
retain their original class distribution throughout every experiment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_class_weight


def compute_class_weight_config(y_train: np.ndarray) -> dict[str, Any]:
    """Compute balanced class weights and XGBoost ``scale_pos_weight`` from train only."""
    arr = np.asarray(y_train, dtype=int)
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=arr)
    n_neg = int((arr == 0).sum())
    n_pos = int((arr == 1).sum())
    if n_pos == 0:
        raise ValueError("Training target contains zero positive (fraud) samples.")

    return {
        "sklearn_class_weight": {
            "0": round(float(weights[0]), 6),
            "1": round(float(weights[1]), 6),
        },
        "sklearn_class_weight_int_keys": {
            0: float(weights[0]),
            1: float(weights[1]),
        },
        "xgboost_scale_pos_weight": round(float(n_neg / n_pos), 6),
        "train_legitimate_count": n_neg,
        "train_fraud_count": n_pos,
    }


def apply_smote_train_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sampling_strategy: float = 0.1,
    k_neighbors: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply SMOTE strictly to training features and labels.

    Parameters
    ----------
    X_train, y_train:
        Preprocessed training split only. Never pass validation or test data.
    sampling_strategy:
        Desired minority-to-majority ratio after oversampling (e.g., ``0.1``
        means 1 fraud : 10 legitimate; ``1.0`` means 1 : 1 balance).
    k_neighbors:
        Number of nearest neighbors used by SMOTE.
    random_state:
        Deterministic random seed.
    """
    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    X_resampled = np.asarray(X_resampled, dtype=np.float64)
    y_resampled = np.asarray(y_resampled, dtype=np.int64)

    summary = {
        "sampling_strategy": sampling_strategy,
        "k_neighbors": k_neighbors,
        "random_state": random_state,
        "before_total": int(len(y_train)),
        "before_legitimate": int((y_train == 0).sum()),
        "before_fraud": int((y_train == 1).sum()),
        "before_fraud_pct": round(float(np.mean(y_train) * 100.0), 4),
        "after_total": int(len(y_resampled)),
        "after_legitimate": int((y_resampled == 0).sum()),
        "after_fraud": int((y_resampled == 1).sum()),
        "after_fraud_pct": round(float(np.mean(y_resampled) * 100.0), 4),
        "synthetic_fraud_created": int((y_resampled == 1).sum() - (y_train == 1).sum()),
    }
    return X_resampled, y_resampled, summary


def _evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-appropriate classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total": int(len(y_true)),
            "legitimate": int((y_true == 0).sum()),
            "fraud": int((y_true == 1).sum()),
            "fraud_pct": round(float(np.mean(y_true) * 100.0), 4),
        },
    }


def run_imbalance_experiments(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
    save_smote_dir: Path | None = Path("data/processed"),
    class_weights_path: Path | None = Path("models/class_weights.json"),
) -> dict[str, Any]:
    """Run controlled experiments comparing Baseline, Class Weights, and SMOTE.

    Uses a deterministic ``LogisticRegression`` probe solely to compare how
    each imbalance strategy affects precision, recall, F1, PR-AUC, and ROC-AUC
    on identical untouched validation and test sets.
    """
    # Snapshot test distribution fingerprint to prove test stays untouched
    test_fraud_before = int((y_test == 1).sum())
    test_total_before = int(len(y_test))
    val_fraud_before = int((y_val == 1).sum())
    val_total_before = int(len(y_val))

    cw_config = compute_class_weight_config(y_train)
    if class_weights_path is not None:
        class_weights_path.parent.mkdir(parents=True, exist_ok=True)
        cw_serializable = {
            "sklearn_class_weight": cw_config["sklearn_class_weight"],
            "xgboost_scale_pos_weight": cw_config["xgboost_scale_pos_weight"],
            "train_legitimate_count": cw_config["train_legitimate_count"],
            "train_fraud_count": cw_config["train_fraud_count"],
            "computed_on": "training_split_only",
        }
        class_weights_path.write_text(
            json.dumps(cw_serializable, indent=2), encoding="utf-8"
        )

    results: list[dict[str, Any]] = []

    # Experiment 1: Baseline (no class weights, no resampling)
    base_model = LogisticRegression(max_iter=1000, random_state=random_state)
    base_model.fit(X_train, y_train)
    results.append(
        {
            "experiment": "baseline_unweighted",
            "strategy": "No resampling, default uniform weights",
            "train_distribution": {
                "total": int(len(y_train)),
                "legitimate": int((y_train == 0).sum()),
                "fraud": int((y_train == 1).sum()),
                "fraud_pct": round(float(np.mean(y_train) * 100.0), 4),
            },
            "validation_metrics": _evaluate_predictions(
                y_val, base_model.predict_proba(X_val)[:, 1]
            ),
            "test_metrics": _evaluate_predictions(
                y_test, base_model.predict_proba(X_test)[:, 1]
            ),
        }
    )

    # Experiment 2: Class weights (balanced)
    cw_model = LogisticRegression(
        class_weight=cw_config["sklearn_class_weight_int_keys"],
        max_iter=1000,
        random_state=random_state,
    )
    cw_model.fit(X_train, y_train)
    results.append(
        {
            "experiment": "class_weights_balanced",
            "strategy": (
                f"Balanced class weights "
                f"(0: {cw_config['sklearn_class_weight']['0']:.4f}, "
                f"1: {cw_config['sklearn_class_weight']['1']:.2f})"
            ),
            "train_distribution": {
                "total": int(len(y_train)),
                "legitimate": int((y_train == 0).sum()),
                "fraud": int((y_train == 1).sum()),
                "fraud_pct": round(float(np.mean(y_train) * 100.0), 4),
            },
            "validation_metrics": _evaluate_predictions(
                y_val, cw_model.predict_proba(X_val)[:, 1]
            ),
            "test_metrics": _evaluate_predictions(
                y_test, cw_model.predict_proba(X_test)[:, 1]
            ),
        }
    )

    # Experiments 3 & 4: SMOTE applied strictly to training split
    smote_summaries: dict[str, dict[str, Any]] = {}
    saved_smote_paths: list[str] = []
    for ratio, exp_name, save_name in [
        (0.1, "smote_ratio_0_1", "train_smote_01.npz"),
        (1.0, "smote_ratio_1_0", "train_smote_balanced.npz"),
    ]:
        X_tr_sm, y_tr_sm, sm_summary = apply_smote_train_only(
            X_train,
            y_train,
            sampling_strategy=ratio,
            k_neighbors=5,
            random_state=random_state,
        )
        smote_summaries[exp_name] = sm_summary

        if save_smote_dir is not None:
            save_smote_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_smote_dir / save_name
            np.savez_compressed(out_path, X_train=X_tr_sm, y_train=y_tr_sm)
            saved_smote_paths.append(out_path.as_posix())

        sm_model = LogisticRegression(max_iter=1000, random_state=random_state)
        sm_model.fit(X_tr_sm, y_tr_sm)
        results.append(
            {
                "experiment": exp_name,
                "strategy": f"Train-only SMOTE (sampling_strategy={ratio})",
                "train_distribution": {
                    "total": sm_summary["after_total"],
                    "legitimate": sm_summary["after_legitimate"],
                    "fraud": sm_summary["after_fraud"],
                    "fraud_pct": sm_summary["after_fraud_pct"],
                },
                "validation_metrics": _evaluate_predictions(
                    y_val, sm_model.predict_proba(X_val)[:, 1]
                ),
                "test_metrics": _evaluate_predictions(
                    y_test, sm_model.predict_proba(X_test)[:, 1]
                ),
            }
        )

    # Verify validation and test distributions were completely untouched
    val_unchanged = (
        val_total_before == int(len(y_val))
        and val_fraud_before == int((y_val == 1).sum())
    )
    test_unchanged = (
        test_total_before == int(len(y_test))
        and test_fraud_before == int((y_test == 1).sum())
    )
    if not (val_unchanged and test_unchanged):
        raise RuntimeError("Validation or test class distribution changed during experiments!")

    return {
        "probe_model": "LogisticRegression(max_iter=1000, random_state=42)",
        "decision_threshold": 0.5,
        "class_weight_config": {
            "sklearn_class_weight": cw_config["sklearn_class_weight"],
            "xgboost_scale_pos_weight": cw_config["xgboost_scale_pos_weight"],
        },
        "smote_summaries": smote_summaries,
        "saved_smote_artifacts": saved_smote_paths,
        "holdout_integrity": {
            "validation_untouched": val_unchanged,
            "validation_total": val_total_before,
            "validation_fraud": val_fraud_before,
            "test_untouched": test_unchanged,
            "test_total": test_total_before,
            "test_fraud": test_fraud_before,
        },
        "experiments": results,
    }
