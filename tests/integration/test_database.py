"""Integration tests for SQLAlchemy ORM layer, PostgreSQL DDL, and DB API routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from src.backend.main import create_app
from src.data_processing.loader import load_creditcard_dataset
from src.data_processing.preprocessing import ORDERED_FEATURE_COLUMNS
from src.database.connection import (
    Base,
    DatabaseConfigError,
    DatabaseManager,
    build_database_url,
)
from src.database.crud import (
    fetch_high_risk_transactions,
    fetch_transaction_by_id,
    fetch_transaction_history,
    get_database_summary_stats,
    save_transaction_prediction,
    update_manual_review_status,
)
from src.database.models import AlertStatus, FraudAlert, PredictionResult, Transaction


class TestDatabaseLayer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_intelliguard.db"
        self.db = DatabaseManager(database_url=f"sqlite:///{self.db_path.as_posix()}")
        self.assertTrue(self.db.initialize(create_tables=True))

    def tearDown(self) -> None:
        self.db.dispose()
        self.tmp_dir.cleanup()

    def _sample_features(self, amount: float = 42.5) -> dict[str, float]:
        feats = {f"V{i}": 0.0 for i in range(1, 29)}
        feats["Time"] = 1000.0
        feats["Amount"] = amount
        return feats

    def test_env_var_credentials_never_hardcoded(self) -> None:
        with self.assertRaises(DatabaseConfigError):
            build_database_url(env={})

        url = build_database_url(
            env={
                "POSTGRES_HOST": "db.example.local",
                "POSTGRES_PORT": "5433",
                "POSTGRES_DB": "intelliguard",
                "POSTGRES_USER": "ig_user",
                "POSTGRES_PASSWORD": "p@ss/word:with?chars",
            }
        )
        self.assertEqual(url.drivername, "postgresql+psycopg2")
        self.assertEqual(url.host, "db.example.local")
        self.assertEqual(url.port, 5433)
        self.assertEqual(url.database, "intelliguard")
        self.assertEqual(url.password, "p@ss/word:with?chars")

    def test_postgresql_ddl_compilation_uses_jsonb_and_expected_tables(self) -> None:
        pg_dialect = postgresql.dialect()
        table_names = set(Base.metadata.tables.keys())
        self.assertEqual(
            table_names, {"transactions", "prediction_results", "fraud_alerts"}
        )

        tx_ddl = str(CreateTable(Transaction.__table__).compile(dialect=pg_dialect))
        pred_ddl = str(CreateTable(PredictionResult.__table__).compile(dialect=pg_dialect))
        alert_ddl = str(CreateTable(FraudAlert.__table__).compile(dialect=pg_dialect))

        self.assertIn("JSONB", tx_ddl)
        self.assertIn("JSONB", pred_ddl)
        self.assertIn("FOREIGN KEY(transaction_id) REFERENCES transactions (id)", pred_ddl)
        self.assertIn("FOREIGN KEY(prediction_id) REFERENCES prediction_results (id)", alert_ddl)

    def test_crud_save_fetch_high_risk_and_review(self) -> None:
        with self.db.session_scope() as session:
            # 1. Low-risk legitimate transaction (should NOT create alert)
            low_saved = save_transaction_prediction(
                session=session,
                transaction_data=self._sample_features(amount=15.0),
                prediction_data={
                    "model_run_id": "rf_class_weight",
                    "model_family": "Random Forest",
                    "fraud_probability": 0.02,
                    "predicted_class": 0,
                    "predicted_label": "LEGITIMATE",
                    "decision_threshold": 0.369763,
                    "risk_score": 2.0,
                    "risk_category": "Low",
                    "shap_explanation": {"supported": True, "top_features": []},
                },
            )
            self.assertIsNone(low_saved["alert_id"])

            # 2. High-risk fraud transaction (MUST auto-create PENDING alert)
            high_saved = save_transaction_prediction(
                session=session,
                transaction_data=self._sample_features(amount=999.0),
                prediction_data={
                    "model_run_id": "rf_class_weight",
                    "model_family": "Random Forest",
                    "fraud_probability": 0.94,
                    "predicted_class": 1,
                    "predicted_label": "FRAUD",
                    "decision_threshold": 0.369763,
                    "risk_score": 94.0,
                    "risk_category": "High",
                    "shap_explanation": {"supported": True, "top_features": []},
                },
            )
            self.assertIsNotNone(high_saved["alert_id"])
            self.assertEqual(high_saved["alert_status"], AlertStatus.PENDING.value)

            # History fetch
            history = fetch_transaction_history(session, limit=10)
            self.assertEqual(len(history), 2)

            # High-risk fetch
            high_risk = fetch_high_risk_transactions(session, min_risk_score=70.0)
            self.assertEqual(len(high_risk), 1)
            self.assertEqual(high_risk[0]["transaction_id"], high_saved["transaction_id"])

            # Detail fetch includes features
            detail = fetch_transaction_by_id(session, high_saved["transaction_id"])
            self.assertIsNotNone(detail)
            self.assertIn("features", detail)
            self.assertEqual(detail["amount"], 999.0)

            # Manual review update on flagged transaction
            updated = update_manual_review_status(
                session=session,
                transaction_id=high_saved["transaction_id"],
                new_status=AlertStatus.CONFIRMED_FRAUD,
                reviewer_notes="Verified unauthorized charge with cardholder.",
            )
            self.assertEqual(updated["alert_status"], "CONFIRMED_FRAUD")
            self.assertIsNotNone(updated["reviewed_at"])

            # Manual review creates alert when reviewing an unflagged transaction
            manual_low = update_manual_review_status(
                session=session,
                transaction_id=low_saved["transaction_id"],
                new_status="CLEARED",
                reviewer_notes="No issues found.",
            )
            self.assertEqual(manual_low["alert_status"], "CLEARED")

            # Missing transaction raises LookupError
            with self.assertRaises(LookupError):
                update_manual_review_status(session, 99999, "CLEARED")

            stats = get_database_summary_stats(session)
            self.assertEqual(stats["total_transactions"], 2)
            self.assertEqual(stats["fraud_flagged_count"], 1)
            self.assertEqual(stats["high_risk_count"], 1)
            self.assertEqual(stats["pending_alerts_count"], 0)
            self.assertAlmostEqual(stats["average_risk_score"], 48.0, places=2)

    @unittest.skipUnless(
        Path("models/best_fraud_model.joblib").exists(),
        "Trained model artifact missing.",
    )
    def test_fastapi_db_end_to_end_roundtrip(self) -> None:
        df = load_creditcard_dataset()
        fraud_payload = {
            c: float(df[df["Class"] == 1].iloc[0][c]) for c in ORDERED_FEATURE_COLUMNS
        }
        legit_payload = {
            c: float(df[df["Class"] == 0].iloc[0][c]) for c in ORDERED_FEATURE_COLUMNS
        }

        app = create_app(db_manager=self.db)
        with TestClient(app) as client:
            health = client.get("/health").json()
            self.assertTrue(health["database_configured"])
            self.assertTrue(health["database_connected"])

            p_fraud = client.post("/predict?top_n=3", json=fraud_payload)
            self.assertEqual(p_fraud.status_code, 200)
            fraud_body = p_fraud.json()
            self.assertTrue(fraud_body["persisted"])
            self.assertIsNotNone(fraud_body["transaction_id"])
            self.assertIsNotNone(fraud_body["alert_id"])
            self.assertEqual(fraud_body["alert_status"], "PENDING")

            p_legit = client.post("/predict?top_n=3", json=legit_payload)
            self.assertEqual(p_legit.status_code, 200)
            self.assertTrue(p_legit.json()["persisted"])
            self.assertIsNone(p_legit.json()["alert_id"])

            hist = client.get("/transactions")
            self.assertEqual(hist.status_code, 200)
            self.assertEqual(hist.json()["count"], 2)

            high = client.get("/transactions/high-risk?min_risk_score=50")
            self.assertEqual(high.status_code, 200)
            self.assertEqual(high.json()["count"], 1)

            tx_id = fraud_body["transaction_id"]
            detail = client.get(f"/transactions/{tx_id}")
            self.assertEqual(detail.status_code, 200)
            self.assertEqual(detail.json()["prediction"]["predicted_class"], 1)

            review = client.patch(
                f"/transactions/{tx_id}/review",
                json={
                    "alert_status": "UNDER_REVIEW",
                    "reviewer_notes": "Escalated to fraud ops.",
                },
            )
            self.assertEqual(review.status_code, 200)
            self.assertEqual(review.json()["alert_status"], "UNDER_REVIEW")

            summary = client.get("/transactions/summary")
            self.assertEqual(summary.status_code, 200)
            self.assertEqual(summary.json()["total_transactions"], 2)

            self.assertEqual(client.get("/transactions/999999").status_code, 404)

    def test_transactions_routes_return_503_when_unconfigured(self) -> None:
        unconfigured_db = DatabaseManager()
        # Explicitly do NOT initialize with credentials
        app = create_app(db_manager=unconfigured_db)
        with TestClient(app) as client:
            resp = client.get("/transactions")
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(resp.json()["error"], "database_unavailable")


if __name__ == "__main__":
    unittest.main()
