"""Unit tests for IntelliGuard Streamlit frontend helpers, charts, and loaders."""

from __future__ import annotations

import unittest
from pathlib import Path

import plotly.graph_objects as go

from src.frontend.api_client import IntelliGuardApiClient
from src.frontend.components.charts import (
    build_confusion_matrix_heatmap,
    build_global_shap_bar,
    build_model_comparison_bar,
    build_risk_distribution_chart,
    build_risk_gauge,
    build_risk_tier_donut,
    build_shap_waterfall_bar,
)
from src.frontend.components.ui import format_transaction_dataframe
from src.frontend.data_loaders import (
    load_best_model_metadata,
    load_global_shap,
    load_model_comparison_results,
    load_real_example_transaction,
)
from src.frontend.theme import DARK_PALETTE, LIGHT_PALETTE


class TestFrontendHelpers(unittest.TestCase):
    def test_api_client_handles_connection_failure_gracefully(self) -> None:
        # Unused local port returns structured error rather than raising
        client = IntelliGuardApiClient(base_url="http://127.0.0.1:59999", timeout=1.0)
        res = client.get_health()
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "connection_error")
        self.assertIsNotNone(res.error)

    def test_data_loaders_return_none_for_missing_files_no_dummies(self) -> None:
        self.assertIsNone(load_model_comparison_results(Path("does_not_exist.json")))
        self.assertIsNone(load_best_model_metadata(Path("does_not_exist.json")))
        self.assertIsNone(load_global_shap(Path("does_not_exist.json")))

    def test_real_artifacts_and_plotly_charts_build_cleanly(self) -> None:
        comp = load_model_comparison_results()
        global_shap = load_global_shap()
        self.assertIsNotNone(comp)
        self.assertIsNotNone(global_shap)

        for palette in (DARK_PALETTE, LIGHT_PALETTE):
            self.assertIsInstance(build_risk_gauge(69.47, "Medium", 36.98, palette), go.Figure)
            self.assertIsInstance(
                build_model_comparison_bar(comp["supervised_results"], "test_tuned", palette),
                go.Figure,
            )
            self.assertIsInstance(
                build_confusion_matrix_heatmap({"tn": 100, "fp": 2, "fn": 3, "tp": 20}, "CM", palette),
                go.Figure,
            )
            self.assertIsInstance(
                build_global_shap_bar(global_shap["features_ranked"], palette, top_k=10),
                go.Figure,
            )
            self.assertIsInstance(
                build_shap_waterfall_bar(
                    [{"feature": "V14", "preprocessed_value": -4.2, "shap_value": 0.11}],
                    palette,
                ),
                go.Figure,
            )

        sample_items = [
            {
                "transaction_id": 1,
                "time_seconds": 406.0,
                "amount": 100.0,
                "created_at": "2026-12-29T10:00:00+00:00",
                "prediction": {
                    "risk_score": 82.5,
                    "risk_category": "High",
                    "fraud_probability": 0.825,
                    "predicted_label": "FRAUD",
                },
                "alert": {"alert_status": "PENDING"},
            }
        ]
        df = format_transaction_dataframe(sample_items)
        self.assertEqual(df.loc[0, "Risk"], "🔴 High")
        self.assertIsInstance(build_risk_distribution_chart(sample_items, DARK_PALETTE), go.Figure)
        self.assertIsInstance(build_risk_tier_donut(sample_items, LIGHT_PALETTE), go.Figure)

    def test_load_real_example_transaction_exact_30_features(self) -> None:
        if not Path("data/raw/creditcard.csv").exists():
            self.skipTest("creditcard.csv not available.")
        row = load_real_example_transaction(target_class=1, row_offset=0)
        self.assertIsNotNone(row)
        self.assertEqual(len(row), 30)
        self.assertIn("Time", row)
        self.assertIn("Amount", row)
        self.assertNotIn("Class", row)


if __name__ == "__main__":
    unittest.main()
