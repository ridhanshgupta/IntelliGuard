"""Repository / CRUD functions for IntelliGuard PostgreSQL persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from src.database.models import AlertStatus, FraudAlert, PredictionResult, Transaction


def _serialize_record(
    tx: Transaction,
    pred: PredictionResult | None,
    alert: FraudAlert | None,
    include_features: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "transaction_id": tx.id,
        "time_seconds": tx.time_seconds,
        "amount": tx.amount,
        "created_at": tx.created_at.isoformat() if tx.created_at else None,
        "prediction": None,
        "alert": None,
    }
    if include_features:
        payload["features"] = tx.features

    if pred is not None:
        payload["prediction"] = {
            "prediction_id": pred.id,
            "model_run_id": pred.model_run_id,
            "model_family": pred.model_family,
            "fraud_probability": pred.fraud_probability,
            "predicted_class": pred.predicted_class,
            "predicted_label": pred.predicted_label,
            "decision_threshold": pred.decision_threshold,
            "risk_score": pred.risk_score,
            "risk_category": pred.risk_category,
            "shap_explanation": pred.shap_explanation,
            "created_at": pred.created_at.isoformat() if pred.created_at else None,
        }

    if alert is not None:
        payload["alert"] = {
            "alert_id": alert.id,
            "alert_status": alert.alert_status,
            "risk_score": alert.risk_score,
            "risk_category": alert.risk_category,
            "reviewer_notes": alert.reviewer_notes,
            "reviewed_at": alert.reviewed_at.isoformat() if alert.reviewed_at else None,
            "created_at": alert.created_at.isoformat() if alert.created_at else None,
            "updated_at": alert.updated_at.isoformat() if alert.updated_at else None,
        }
    return payload


def save_transaction_prediction(
    session: Session,
    transaction_data: dict[str, float],
    prediction_data: dict[str, Any],
    alert_on_medium: bool = False,
) -> dict[str, Any]:
    """Persist transaction, prediction result, and fraud alert (when flagged).

    Creates a ``FraudAlert`` with status ``PENDING`` whenever the transaction is
    classified as fraud (``predicted_class == 1``) or ``risk_category == 'High'``
    (and optionally ``Medium`` if ``alert_on_medium=True``).
    """
    tx = Transaction(
        time_seconds=float(transaction_data["Time"]),
        amount=float(transaction_data["Amount"]),
        features={k: float(v) for k, v in transaction_data.items()},
    )
    session.add(tx)
    session.flush()  # Populate tx.id

    pred = PredictionResult(
        transaction_id=tx.id,
        model_run_id=str(prediction_data["model_run_id"]),
        model_family=str(prediction_data["model_family"]),
        fraud_probability=float(prediction_data["fraud_probability"]),
        predicted_class=int(prediction_data["predicted_class"]),
        predicted_label=str(prediction_data["predicted_label"]),
        decision_threshold=float(prediction_data["decision_threshold"]),
        risk_score=float(prediction_data["risk_score"]),
        risk_category=str(prediction_data["risk_category"]),
        shap_explanation=prediction_data.get("shap_explanation"),
    )
    session.add(pred)
    session.flush()  # Populate pred.id

    should_alert = (
        pred.predicted_class == 1
        or pred.risk_category == "High"
        or (alert_on_medium and pred.risk_category == "Medium")
    )
    alert: FraudAlert | None = None
    if should_alert:
        alert = FraudAlert(
            transaction_id=tx.id,
            prediction_id=pred.id,
            risk_score=pred.risk_score,
            risk_category=pred.risk_category,
            alert_status=AlertStatus.PENDING.value,
        )
        session.add(alert)
        session.flush()

    session.commit()
    return {
        "transaction_id": tx.id,
        "prediction_id": pred.id,
        "alert_id": alert.id if alert is not None else None,
        "alert_status": alert.alert_status if alert is not None else None,
    }


def fetch_transaction_history(
    session: Session,
    limit: int = 50,
    offset: int = 0,
    risk_category: str | None = None,
    predicted_class: int | None = None,
    alert_status: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch paginated transaction history with predictions and alert statuses."""
    stmt = (
        select(Transaction, PredictionResult, FraudAlert)
        .join(PredictionResult, PredictionResult.transaction_id == Transaction.id)
        .outerjoin(FraudAlert, FraudAlert.transaction_id == Transaction.id)
    )

    if risk_category is not None:
        stmt = stmt.where(PredictionResult.risk_category == risk_category)
    if predicted_class is not None:
        stmt = stmt.where(PredictionResult.predicted_class == predicted_class)
    if alert_status is not None:
        stmt = stmt.where(FraudAlert.alert_status == alert_status)

    stmt = (
        stmt.order_by(desc(Transaction.created_at), desc(Transaction.id))
        .limit(limit)
        .offset(offset)
    )
    rows = session.execute(stmt).all()
    return [
        _serialize_record(tx, pred, alert, include_features=False)
        for tx, pred, alert in rows
    ]


def fetch_high_risk_transactions(
    session: Session,
    min_risk_score: float = 70.0,
    limit: int = 50,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Fetch transactions flagged as High risk or meeting ``min_risk_score``."""
    stmt = (
        select(Transaction, PredictionResult, FraudAlert)
        .join(PredictionResult, PredictionResult.transaction_id == Transaction.id)
        .outerjoin(FraudAlert, FraudAlert.transaction_id == Transaction.id)
        .where(
            (PredictionResult.risk_category == "High")
            | (PredictionResult.risk_score >= min_risk_score)
        )
        .order_by(desc(PredictionResult.risk_score), desc(Transaction.created_at))
        .limit(limit)
        .offset(offset)
    )
    rows = session.execute(stmt).all()
    return [
        _serialize_record(tx, pred, alert, include_features=False)
        for tx, pred, alert in rows
    ]


def fetch_transaction_by_id(
    session: Session,
    transaction_id: int,
) -> dict[str, Any] | None:
    """Fetch full details for a single transaction including raw features & SHAP."""
    stmt = (
        select(Transaction)
        .options(
            joinedload(Transaction.predictions),
            joinedload(Transaction.alert),
        )
        .where(Transaction.id == transaction_id)
    )
    tx = session.execute(stmt).unique().scalar_one_or_none()
    if tx is None:
        return None
    latest_pred = tx.predictions[0] if tx.predictions else None
    return _serialize_record(tx, latest_pred, tx.alert, include_features=True)


def update_manual_review_status(
    session: Session,
    transaction_id: int,
    new_status: AlertStatus | str,
    reviewer_notes: str | None = None,
) -> dict[str, Any]:
    """Update (or create) a fraud alert with the analyst's manual review status."""
    status_enum = (
        new_status
        if isinstance(new_status, AlertStatus)
        else AlertStatus(str(new_status).upper())
    )

    tx = session.get(Transaction, transaction_id)
    if tx is None:
        raise LookupError(f"Transaction {transaction_id} not found.")

    latest_pred = session.execute(
        select(PredictionResult)
        .where(PredictionResult.transaction_id == transaction_id)
        .order_by(desc(PredictionResult.created_at), desc(PredictionResult.id))
        .limit(1)
    ).scalar_one_or_none()
    if latest_pred is None:
        raise LookupError(f"No prediction found for transaction {transaction_id}.")

    now = datetime.now(timezone.utc)
    alert = session.execute(
        select(FraudAlert).where(FraudAlert.transaction_id == transaction_id)
    ).scalar_one_or_none()

    if alert is None:
        alert = FraudAlert(
            transaction_id=tx.id,
            prediction_id=latest_pred.id,
            risk_score=latest_pred.risk_score,
            risk_category=latest_pred.risk_category,
            alert_status=status_enum.value,
            reviewer_notes=reviewer_notes,
            reviewed_at=now,
            updated_at=now,
        )
        session.add(alert)
    else:
        alert.alert_status = status_enum.value
        if reviewer_notes is not None:
            alert.reviewer_notes = reviewer_notes
        alert.reviewed_at = now
        alert.updated_at = now

    session.commit()
    session.refresh(alert)

    return {
        "alert_id": alert.id,
        "transaction_id": alert.transaction_id,
        "prediction_id": alert.prediction_id,
        "alert_status": alert.alert_status,
        "risk_score": alert.risk_score,
        "risk_category": alert.risk_category,
        "reviewer_notes": alert.reviewer_notes,
        "reviewed_at": alert.reviewed_at.isoformat() if alert.reviewed_at else None,
        "updated_at": alert.updated_at.isoformat() if alert.updated_at else None,
    }


def get_database_summary_stats(session: Session) -> dict[str, Any]:
    """Aggregate summary KPIs across stored transactions, predictions, and alerts."""
    total_tx = int(session.scalar(select(func.count(Transaction.id))) or 0)
    fraud_flagged = int(
        session.scalar(
            select(func.count(PredictionResult.id)).where(
                PredictionResult.predicted_class == 1
            )
        )
        or 0
    )
    high_risk = int(
        session.scalar(
            select(func.count(PredictionResult.id)).where(
                PredictionResult.risk_category == "High"
            )
        )
        or 0
    )
    pending_alerts = int(
        session.scalar(
            select(func.count(FraudAlert.id)).where(
                FraudAlert.alert_status == AlertStatus.PENDING.value
            )
        )
        or 0
    )
    avg_risk = float(
        session.scalar(select(func.avg(PredictionResult.risk_score))) or 0.0
    )

    return {
        "total_transactions": total_tx,
        "fraud_flagged_count": fraud_flagged,
        "high_risk_count": high_risk,
        "pending_alerts_count": pending_alerts,
        "average_risk_score": round(avg_risk, 2),
    }
