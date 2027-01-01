"""Pytest end-to-end integration tests across ML, SHAP, FastAPI, and DB layers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.main import create_app
from src.backend.services.scoring_service import FraudScoringService
from src.config.settings import Settings
from src.data_processing.loader import load_creditcard_dataset
from src.data_processing.preprocessing import ORDERED_FEATURE_COLUMNS, load_preprocessor
from src.database.connection import DatabaseManager
from src.database.crud import (
    fetch_transaction_history,
    save_transaction_prediction,
    update_manual_review_status,
)
from src.ml.explain import FraudExplainer


@pytest.fixture(scope="module")
def sample_rows() -> tuple[dict[str, float], dict[str, float]]:
    csv_path = Path("data/raw/creditcard.csv")
    if not csv_path.exists():
        pytest.skip("data/raw/creditcard.csv not present.")
    df = load_creditcard_dataset(csv_path)
    legit = {c: float(df[df["Class"] == 0].iloc[0][c]) for c in ORDERED_FEATURE_COLUMNS}
    fraud = {c: float(df[df["Class"] == 1].iloc[0][c]) for c in ORDERED_FEATURE_COLUMNS}
    return legit, fraud


@pytest.fixture()
def temp_db(tmp_path: Path) -> DatabaseManager:
    db = DatabaseManager(database_url=f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}")
    assert db.initialize(create_tables=True)
    yield db
    db.dispose()


def test_corrupted_model_artifact_returns_503_gracefully(tmp_path: Path) -> None:
    bad_model = tmp_path / "bad_model.joblib"
    bad_meta = tmp_path / "bad_meta.json"
    bad_prep = tmp_path / "bad_prep.joblib"
    bad_model.write_bytes(b"corrupted-not-a-valid-joblib-payload")
    bad_meta.write_text("{not valid json", encoding="utf-8")
    bad_prep.write_bytes(b"corrupted")

    service = FraudScoringService(
        Settings(
            model_path=bad_model,
            model_metadata_path=bad_meta,
            preprocessor_path=bad_prep,
        )
    )
    service.load_artifacts()
    assert not service.model_loaded
    assert service.load_error is not None

    app = create_app(scoring_service=service)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False


def test_metadata_feature_count_mismatch_fails_safely(tmp_path: Path) -> None:
    if not Path("models/best_fraud_model.joblib").exists():
        pytest.skip("Model artifact not present.")
    bad_meta = tmp_path / "meta.json"
    bad_meta.write_text(
        json.dumps(
            {
                "model_run_id": "bad",
                "model_family": "Test",
                "selected_threshold": 0.5,
                "feature_order": ["Time", "Amount"],
            }
        ),
        encoding="utf-8",
    )
    service = FraudScoringService(
        Settings(
            model_path=Path("models/best_fraud_model.joblib"),
            model_metadata_path=bad_meta,
            preprocessor_path=Path("models/preprocessor.joblib"),
        )
    )
    service.load_artifacts()
    assert not service.model_loaded
    assert "mismatch" in (service.load_error or "").lower()


def test_prediction_consistency_across_direct_shap_and_api(
    sample_rows: tuple[dict[str, float], dict[str, float]],
    temp_db: DatabaseManager,
) -> None:
    if not Path("models/best_fraud_model.joblib").exists():
        pytest.skip("Model artifact not present.")

    legit, fraud = sample_rows
    model = joblib.load("models/best_fraud_model.joblib")
    preprocessor = load_preprocessor("models/preprocessor.joblib")
    explainer = FraudExplainer()

    app = create_app(db_manager=temp_db)
    with TestClient(app) as client:
        for row in (legit, fraud):
            df = pd.DataFrame([row])[list(ORDERED_FEATURE_COLUMNS)]
            direct_prob = float(model.predict_proba(preprocessor.transform(df))[0, 1])
            shap_res = explainer.explain_transaction(row, top_n=5)

            # Repeated API predictions must be deterministic and identical
            resp1 = client.post("/predict?top_n=5", json=row)
            resp2 = client.post("/predict?top_n=5&persist=false", json=row)
            assert resp1.status_code == 200
            assert resp2.status_code == 200
            b1, b2 = resp1.json(), resp2.json()

            assert math.isclose(b1["fraud_probability"], direct_prob, abs_tol=1e-5)
            assert math.isclose(b1["fraud_probability"], shap_res["predicted_probability"], abs_tol=1e-5)
            assert b1["fraud_probability"] == b2["fraud_probability"]
            assert b1["risk_score"] == b2["risk_score"]
            assert b1["risk_category"] == b2["risk_category"]
            assert b1["shap_explanation"]["additivity_abs_error"] < 1e-4
            assert b1["persisted"] is True
            assert b2["persisted"] is False


def test_invalid_inputs_nan_inf_wrong_types_and_query_bounds(
    sample_rows: tuple[dict[str, float], dict[str, float]],
    temp_db: DatabaseManager,
) -> None:
    legit, _ = sample_rows
    app = create_app(db_manager=temp_db)
    with TestClient(app) as client:
        # Wrong type string for Amount
        bad_type = dict(legit)
        bad_type["Amount"] = "not-a-number"  # type: ignore[assignment]
        assert client.post("/predict", json=bad_type).status_code == 422

        # Raw JSON containing NaN / Infinity must be rejected cleanly (400/422)
        for bad_literal in ("NaN", "Infinity", "-Infinity"):
            bad_json = json.dumps(legit).replace(
                f'"Amount": {legit["Amount"]}', f'"Amount": {bad_literal}'
            )
            assert (
                client.post(
                    "/predict",
                    content=bad_json,
                    headers={"Content-Type": "application/json"},
                ).status_code
                in {400, 422}
            )

        # Invalid empty payload
        assert client.post("/predict", json={}).status_code == 422

        # Query param bounds (top_n out of range)
        assert client.post("/predict?top_n=0", json=legit).status_code == 422
        assert client.post("/predict?top_n=100", json=legit).status_code == 422

        # Invalid filter values on /transactions
        assert client.get("/transactions?risk_category=Extreme").status_code == 422
        assert client.get("/transactions?predicted_class=2").status_code == 422
        assert client.get("/transactions?alert_status=UNKNOWN").status_code == 422


def test_cors_allows_patch_for_manual_review(temp_db: DatabaseManager) -> None:
    """Browser clients calling PATCH /transactions/{id}/review need PATCH in CORS."""
    app = create_app(db_manager=temp_db)
    with TestClient(app) as client:
        preflight = client.options(
            "/transactions/1/review",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "PATCH",
            },
        )
        allow_methods = preflight.headers.get("access-control-allow-methods", "")
        assert preflight.status_code == 200
        assert "PATCH" in allow_methods.upper()


def test_sql_injection_safety_and_invalid_review_status(temp_db: DatabaseManager) -> None:
    with temp_db.session_scope() as session:
        feats = {c: 0.0 for c in ORDERED_FEATURE_COLUMNS}
        feats["Amount"] = 50.0
        saved = save_transaction_prediction(
            session=session,
            transaction_data=feats,
            prediction_data={
                "model_run_id": "rf_class_weight",
                "model_family": "Random Forest",
                "fraud_probability": 0.9,
                "predicted_class": 1,
                "predicted_label": "FRAUD",
                "decision_threshold": 0.369763,
                "risk_score": 90.0,
                "risk_category": "High",
                "shap_explanation": {"supported": True},
            },
        )

        # Injection attempt treated as literal parameter -> returns empty safely
        injected = fetch_transaction_history(
            session, risk_category="High' OR '1'='1"
        )
        assert injected == []

        # Database rows remain intact
        assert len(fetch_transaction_history(session)) == 1

        # Invalid review status raises ValueError
        with pytest.raises(ValueError):
            update_manual_review_status(
                session, saved["transaction_id"], "INVALID_STATUS"
            )
