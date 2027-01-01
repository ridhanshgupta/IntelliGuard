"""IntelliGuard PostgreSQL database layer."""

from src.database.connection import (
    Base,
    DatabaseConfigError,
    DatabaseManager,
    build_database_url,
    create_db_engine,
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

__all__ = [
    "AlertStatus",
    "Base",
    "DatabaseConfigError",
    "DatabaseManager",
    "FraudAlert",
    "PredictionResult",
    "Transaction",
    "build_database_url",
    "create_db_engine",
    "fetch_high_risk_transactions",
    "fetch_transaction_by_id",
    "fetch_transaction_history",
    "get_database_summary_stats",
    "save_transaction_prediction",
    "update_manual_review_status",
]
