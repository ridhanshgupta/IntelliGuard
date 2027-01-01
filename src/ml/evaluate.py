"""Model evaluation metrics and validation-only threshold tuning for IntelliGuard."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-aware fraud detection metrics at a given threshold.

    Accuracy is included strictly as a reference value and must never be used
    alone for model selection on severely imbalanced fraud datasets.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    scores_arr = np.asarray(y_scores, dtype=float)
    y_pred = (scores_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 6),
        "pr_auc": round(float(average_precision_score(y_true_arr, scores_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, scores_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 6),
        "accuracy_ref_only": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total": int(len(y_true_arr)),
            "legitimate": int((y_true_arr == 0).sum()),
            "fraud": int((y_true_arr == 1).sum()),
        },
    }


def compute_binary_prediction_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
) -> dict[str, Any]:
    """Evaluate hard binary predictions (e.g. Isolation Forest native labels)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    scores_arr = np.asarray(anomaly_scores, dtype=float)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "pr_auc": round(float(average_precision_score(y_true_arr, scores_arr)), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, scores_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 6),
        "accuracy_ref_only": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support": {
            "total": int(len(y_true_arr)),
            "legitimate": int((y_true_arr == 0).sum()),
            "fraud": int((y_true_arr == 1).sum()),
        },
    }


def find_best_f1_threshold(
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> dict[str, float]:
    """Select the decision threshold maximizing F1 strictly on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_scores)
    # Align arrays: precision_recall_curve returns len(thresholds) + 1 entries
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.divide(
        2.0 * p * r,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )

    best_idx = int(np.argmax(f1_scores))
    return {
        "threshold": float(thresholds[best_idx]),
        "val_f1_at_threshold": float(f1_scores[best_idx]),
        "val_precision_at_threshold": float(p[best_idx]),
        "val_recall_at_threshold": float(r[best_idx]),
    }


def compute_pr_curve_data(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(precision, recall, thresholds)`` for Precision-Recall plotting."""
    return precision_recall_curve(y_true, y_scores)
