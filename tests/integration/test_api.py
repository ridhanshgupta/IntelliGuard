"""Integration tests for IntelliGuard FastAPI backend endpoints."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.backend.main import create_app
from src.backend.services.scoring_service import (
    FraudScoringService,
    compute_risk_score_and_category,
)
from src.config.settings import Settings
from src.data_processing.loader import load_creditcard_dataset
from src.data_processing.preprocessing import ORDERED_FEATURE_COLUMNS, load_preprocessor


@unittest.skipUnless(
    Path("models/best_fraud_model.joblib").exists(),
    "Trained model artifact missing.",
)
class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.client_ctx = TestClient(cls.app)
        cls.client = cls.client_ctx.__enter__()

        df = load_creditcard_dataset()
        cls.legit_row = df[df["Class"] == 0].iloc[0]
        cls.fraud_row = df[df["Class"] == 1].iloc[0]

        cls.direct_model = joblib.load("models/best_fraud_model.joblib")
        cls.direct_preprocessor = load_preprocessor("models/preprocessor.joblib")
        cls.direct_meta = json.loads(
            Path("models/best_model_metadata.json").read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)

    def _row_to_payload(self, row: pd.Series) -> dict[str, float]:
        return {col: float(row[col]) for col in ORDERED_FEATURE_COLUMNS}

    def test_health_endpoint_ready(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "healthy")
        self.assertTrue(body["model_loaded"])
        self.assertTrue(body["preprocessor_loaded"])
        self.assertTrue(body["shap_available"])
        self.assertEqual(body["expected_feature_count"], 30)
        self.assertEqual(body["model_run_id"], self.direct_meta["model_run_id"])

    def test_predict_legitimate_and_fraud_match_trained_model(self) -> None:
        for row, expected_label_hint in [(self.legit_row, 0), (self.fraud_row, 1)]:
            payload = self._row_to_payload(row)
            raw_df = pd.DataFrame([payload])[list(ORDERED_FEATURE_COLUMNS)]
            direct_prob = float(
                self.direct_model.predict_proba(
                    self.direct_preprocessor.transform(raw_df)
                )[0, 1]
            )

            resp = self.client.post("/predict?top_n=5", json=payload)
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            body = resp.json()

            self.assertAlmostEqual(body["fraud_probability"], direct_prob, places=5)
            self.assertAlmostEqual(body["risk_score"], round(direct_prob * 100.0, 2), places=2)
            self.assertIn(body["risk_category"], {"Low", "Medium", "High"})
            self.assertEqual(body["predicted_class"], int(direct_prob >= body["decision_threshold"]))
            self.assertEqual(body["predicted_class"], expected_label_hint)

            shap_info = body["shap_explanation"]
            self.assertTrue(shap_info["supported"])
            self.assertEqual(len(shap_info["top_features"]), 5)
            self.assertLess(shap_info["additivity_abs_error"], 1e-4)

    def test_predict_skip_shap_option(self) -> None:
        payload = self._row_to_payload(self.legit_row)
        resp = self.client.post("/predict?include_shap=false", json=payload)
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(resp.json()["shap_explanation"]["supported"])

    def test_predict_validation_rejects_invalid_and_extra_fields(self) -> None:
        # 1. Missing required feature
        missing = self._row_to_payload(self.legit_row)
        del missing["V14"]
        self.assertEqual(self.client.post("/predict", json=missing).status_code, 422)

        # 2. Extra arbitrary feature forbidden
        extra = self._row_to_payload(self.legit_row)
        extra["device_fingerprint"] = 1.0
        self.assertEqual(self.client.post("/predict", json=extra).status_code, 422)

        # 3. Negative Amount rejected
        neg_amt = self._row_to_payload(self.legit_row)
        neg_amt["Amount"] = -12.5
        self.assertEqual(self.client.post("/predict", json=neg_amt).status_code, 422)

        # 4. Negative Time rejected
        neg_time = self._row_to_payload(self.legit_row)
        neg_time["Time"] = -1.0
        self.assertEqual(self.client.post("/predict", json=neg_time).status_code, 422)

    def test_risk_category_boundaries(self) -> None:
        self.assertEqual(compute_risk_score_and_category(0.0), (0.0, "Low"))
        self.assertEqual(compute_risk_score_and_category(0.2999), (29.99, "Low"))
        self.assertEqual(compute_risk_score_and_category(0.30), (30.0, "Medium"))
        self.assertEqual(compute_risk_score_and_category(0.6999), (69.99, "Medium"))
        self.assertEqual(compute_risk_score_and_category(0.70), (70.0, "High"))
        self.assertEqual(compute_risk_score_and_category(1.0), (100.0, "High"))

    def test_unloaded_model_returns_503(self) -> None:
        broken_service = FraudScoringService(
            Settings(
                model_path=Path("models/does_not_exist.joblib"),
                model_metadata_path=Path("models/does_not_exist.json"),
                preprocessor_path=Path("models/does_not_exist.joblib"),
            )
        )
        broken_service.load_artifacts()
        app = create_app(scoring_service=broken_service)
        with TestClient(app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 503)
            self.assertEqual(health_resp.json()["status"], "degraded")

            pred_resp = client.post(
                "/predict", json=self._row_to_payload(self.legit_row)
            )
            self.assertEqual(pred_resp.status_code, 503)
            self.assertEqual(pred_resp.json()["error"], "model_not_loaded")


if __name__ == "__main__":
    unittest.main()
