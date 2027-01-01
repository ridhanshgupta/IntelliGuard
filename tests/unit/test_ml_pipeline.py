"""Unit tests for IntelliGuard model evaluation, threshold tuning, and selection."""

from __future__ import annotations

import unittest

import numpy as np

from src.ml.evaluate import (
    compute_binary_prediction_metrics,
    compute_classification_metrics,
    find_best_f1_threshold,
)
from src.ml.train import select_best_model


class TestMLPipeline(unittest.TestCase):
    def test_classification_metrics_and_threshold_tuning(self) -> None:
        y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        scores = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 0.7, 0.9])

        metrics = compute_classification_metrics(y_true, scores, threshold=0.5)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 2)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 1)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 0)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 7)
        self.assertAlmostEqual(metrics["recall"], 1.0, places=4)
        self.assertAlmostEqual(metrics["precision"], 2 / 3, places=4)

        best = find_best_f1_threshold(y_true, scores)
        self.assertGreaterEqual(best["val_f1_at_threshold"], 0.99)
        self.assertGreater(best["threshold"], 0.6)

    def test_binary_metrics_for_anomaly_detector(self) -> None:
        y_true = np.array([0, 0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 0])
        scores = np.array([0.1, 0.8, 0.2, 0.9, 0.3])

        metrics = compute_binary_prediction_metrics(y_true, y_pred, scores)
        self.assertEqual(metrics["confusion_matrix"], {"tn": 2, "fp": 1, "fn": 1, "tp": 1})
        self.assertAlmostEqual(metrics["f1"], 0.5, places=4)

    def test_select_best_model_uses_validation_metrics_not_accuracy(self) -> None:
        candidates = [
            {
                "run_id": "model_a",
                "model_family": "Logistic Regression",
                "strategy": "unweighted",
                "validation_tuned": {
                    "pr_auc": 0.70,
                    "f1": 0.65,
                    "accuracy_ref_only": 0.9999,
                    "confusion_matrix": {"fp": 5},
                },
            },
            {
                "run_id": "model_b",
                "model_family": "XGBoost",
                "strategy": "class_weight",
                "validation_tuned": {
                    "pr_auc": 0.85,
                    "f1": 0.80,
                    "accuracy_ref_only": 0.9980,
                    "confusion_matrix": {"fp": 12},
                },
            },
        ]
        selection = select_best_model(candidates)
        self.assertEqual(selection["winner_run_id"], "model_b")
        self.assertEqual(selection["validation_ranking"], ["model_b", "model_a"])


if __name__ == "__main__":
    unittest.main()
