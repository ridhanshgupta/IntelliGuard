"""Pytest Streamlit AppTest suite verifying all 5 pages with offline & live mocked APIs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.frontend.api_client import ApiResult

STREAMLIT_APP_PATH = str(Path(__file__).resolve().parents[2] / "src" / "frontend" / "app.py")

SAMPLE_HEALTH = {
    "status": "healthy",
    "service": "IntelliGuard Fraud Detection API",
    "version": "1.0.0",
    "model_loaded": True,
    "preprocessor_loaded": True,
    "shap_available": True,
    "database_configured": True,
    "database_connected": True,
    "model_run_id": "rf_class_weight",
    "model_family": "Random Forest",
    "decision_threshold": 0.369763,
    "expected_feature_count": 30,
    "detail": None,
}

SAMPLE_TX = {
    "transaction_id": 101,
    "time_seconds": 406.0,
    "amount": 149.95,
    "created_at": "2026-12-29T10:00:00+00:00",
    "prediction": {
        "prediction_id": 201,
        "model_run_id": "rf_class_weight",
        "model_family": "Random Forest",
        "fraud_probability": 0.84,
        "predicted_class": 1,
        "predicted_label": "FRAUD",
        "decision_threshold": 0.369763,
        "risk_score": 84.0,
        "risk_category": "High",
        "shap_explanation": {
            "supported": True,
            "base_value": 0.5,
            "additivity_abs_error": 0.0,
            "top_features": [
                {
                    "rank": 1,
                    "feature": "V14",
                    "raw_value": -4.29,
                    "preprocessed_value": -4.29,
                    "shap_value": 0.14,
                    "abs_shap_value": 0.14,
                    "direction": "increases_fraud_risk",
                }
            ],
        },
    },
    "alert": {
        "alert_id": 301,
        "alert_status": "PENDING",
        "reviewer_notes": "",
    },
}

SAMPLE_PRED_RESPONSE = {
    "fraud_probability": 0.694739,
    "predicted_class": 1,
    "predicted_label": "FRAUD",
    "decision_threshold": 0.369763,
    "risk_score": 69.47,
    "risk_category": "Medium",
    "model_run_id": "rf_class_weight",
    "model_family": "Random Forest",
    "persisted": True,
    "transaction_id": 102,
    "prediction_id": 202,
    "alert_id": 302,
    "alert_status": "PENDING",
    "shap_explanation": {
        "supported": True,
        "base_value": 0.5,
        "shap_sum": 0.194739,
        "additivity_abs_error": 0.0,
        "top_features": [
            {
                "rank": 1,
                "feature": "V14",
                "raw_value": -4.29,
                "preprocessed_value": -4.29,
                "shap_value": 0.1096,
                "abs_shap_value": 0.1096,
                "direction": "increases_fraud_risk",
            }
        ],
        "top_positive_contributors": [
            {
                "rank": 1,
                "feature": "V14",
                "raw_value": -4.29,
                "preprocessed_value": -4.29,
                "shap_value": 0.1096,
                "abs_shap_value": 0.1096,
                "direction": "increases_fraud_risk",
            }
        ],
        "top_negative_contributors": [],
        "note": None,
    },
}


def test_streamlit_all_pages_offline_empty_states() -> None:
    for page in [
        "Overview",
        "Fraud Monitoring",
        "Live Transaction Scorer",
        "Model Performance",
        "SHAP Explainability",
    ]:
        at = AppTest.from_file(STREAMLIT_APP_PATH, default_timeout=20)
        at.run()
        at.sidebar.radio[0].set_value(page).run()
        assert len(at.exception) == 0, f"{page} raised: {at.exception}"


def test_streamlit_connected_mocked_api_all_views() -> None:
    with (
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.get_health",
            return_value=ApiResult(ok=True, status_code=200, data=SAMPLE_HEALTH),
        ),
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.get_summary",
            return_value=ApiResult(
                ok=True,
                status_code=200,
                data={
                    "total_transactions": 1,
                    "fraud_flagged_count": 1,
                    "high_risk_count": 1,
                    "pending_alerts_count": 1,
                    "average_risk_score": 84.0,
                },
            ),
        ),
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.get_transactions",
            return_value=ApiResult(
                ok=True, status_code=200, data={"count": 1, "items": [SAMPLE_TX]}
            ),
        ),
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.get_high_risk_transactions",
            return_value=ApiResult(
                ok=True, status_code=200, data={"count": 1, "items": [SAMPLE_TX]}
            ),
        ),
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.get_transaction_detail",
            return_value=ApiResult(ok=True, status_code=200, data=SAMPLE_TX),
        ),
        patch(
            "src.frontend.api_client.IntelliGuardApiClient.predict_transaction",
            return_value=ApiResult(ok=True, status_code=200, data=SAMPLE_PRED_RESPONSE),
        ),
    ):
        # 1. Overview with live KPIs
        at = AppTest.from_file(STREAMLIT_APP_PATH, default_timeout=20)
        at.run()
        assert len(at.exception) == 0

        # 2. Fraud Monitoring with high-risk queue & detail panel
        at.sidebar.radio[0].set_value("Fraud Monitoring").run()
        assert len(at.exception) == 0

        # 3. Live Transaction Scorer submit button
        at.sidebar.radio[0].set_value("Live Transaction Scorer").run()
        assert len(at.exception) == 0
        # Click the primary form submit button
        submit_btn = [b for b in at.button if "Score Transaction" in b.label][0]
        submit_btn.click().run()
        assert len(at.exception) == 0

        # 4. Light mode toggle on Model Performance
        at.sidebar.toggle[0].set_value(False).run()
        at.sidebar.radio[0].set_value("Model Performance").run()
        assert len(at.exception) == 0

        # 5. SHAP Explainability
        at.sidebar.radio[0].set_value("SHAP Explainability").run()
        assert len(at.exception) == 0
