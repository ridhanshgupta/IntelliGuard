"""Unit tests verifying SHAP explanations match the actual trained model."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.data_processing.loader import load_creditcard_dataset
from src.ml.explain import FraudExplainer, get_top_contributing_features


@unittest.skipUnless(
    Path("models/best_fraud_model.joblib").exists(),
    "Trained model artifact not present.",
)
class TestSHAPExplainability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.explainer = FraudExplainer()
        splits = np.load("data/processed/splits_processed.npz", allow_pickle=True)
        cls.X_test = splits["X_test"]
        cls.y_test = splits["y_test"]

    def test_additivity_matches_actual_model_probability(self) -> None:
        fraud_idx = int(np.where(self.y_test == 1)[0][0])
        exp = self.explainer.explain_transaction(
            self.X_test[fraud_idx], top_n=5, is_preprocessed=True
        )
        direct_prob = float(
            self.explainer.model.predict_proba(self.X_test[fraud_idx : fraud_idx + 1])[0, 1]
        )
        self.assertAlmostEqual(exp["predicted_probability"], direct_prob, places=5)
        self.assertLess(exp["additivity_abs_error"], 1e-4)
        self.assertEqual(len(exp["top_features"]), 5)
        # Verify sorted descending by |shap_value|
        mags = [f["abs_shap_value"] for f in exp["top_features"]]
        self.assertEqual(mags, sorted(mags, reverse=True))
        # Verify directions match signs
        for item in exp["top_features"]:
            if item["shap_value"] > 0:
                self.assertEqual(item["direction"], "increases_fraud_risk")
            elif item["shap_value"] < 0:
                self.assertEqual(item["direction"], "decreases_fraud_risk")

    def test_raw_dict_input_matches_model_features(self) -> None:
        df_head = load_creditcard_dataset().drop(columns=["Class"]).iloc[0]
        raw_dict = {k: float(v) for k, v in df_head.to_dict().items()}
        exp = get_top_contributing_features(
            raw_dict, top_n=6, explainer=self.explainer
        )
        self.assertEqual(len(exp["top_features"]), 6)
        self.assertIn("raw_value", exp["top_features"][0])
        self.assertLess(exp["additivity_abs_error"], 1e-4)
        valid_names = set(self.explainer.feature_names)
        for f in exp["top_features"]:
            self.assertIn(f["feature"], valid_names)


if __name__ == "__main__":
    unittest.main()
