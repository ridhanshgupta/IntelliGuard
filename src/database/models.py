"""SQLAlchemy ORM models for IntelliGuard PostgreSQL tables.

Tables
------
1. ``transactions`` — Raw incoming payment transaction payload (`Time`, `Amount`, `V1`–`V28`).
2. ``prediction_results`` — ML fraud probability, class, risk score/tier, threshold & SHAP JSON.
3. ``fraud_alerts`` — Alert tracking & manual analyst review workflow status.
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.connection import Base

# Use native PostgreSQL JSONB when connected to Postgres; portable JSON otherwise
JSON_TYPE = JSON().with_variant(JSONB(), "postgresql")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AlertStatus(str, enum.Enum):
    """Manual analyst review statuses for fraud alerts."""

    PENDING = "PENDING"
    UNDER_REVIEW = "UNDER_REVIEW"
    CONFIRMED_FRAUD = "CONFIRMED_FRAUD"
    FALSE_POSITIVE = "FALSE_POSITIVE"
    CLEARED = "CLEARED"


class Transaction(Base):
    """1. Transactions table storing incoming payment records."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    time_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    features: Mapped[dict[str, float]] = mapped_column(JSON_TYPE, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )

    predictions: Mapped[list["PredictionResult"]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        order_by="desc(PredictionResult.created_at)",
    )
    alert: Mapped["FraudAlert | None"] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        uselist=False,
    )


class PredictionResult(Base):
    """2. Prediction results table storing ML scores, risk tiers & SHAP payloads."""

    __tablename__ = "prediction_results"
    __table_args__ = (
        Index("ix_prediction_risk_score_desc", "risk_score"),
        Index("ix_prediction_category_created", "risk_category", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("transactions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_run_id: Mapped[str] = mapped_column(String(100), nullable=False)
    model_family: Mapped[str] = mapped_column(String(100), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    predicted_label: Mapped[str] = mapped_column(String(32), nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    shap_explanation: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_TYPE, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )

    transaction: Mapped[Transaction] = relationship(back_populates="predictions")
    alert: Mapped["FraudAlert | None"] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
        uselist=False,
    )


class FraudAlert(Base):
    """3. Fraud alerts table tracking flagged transactions and manual reviews."""

    __tablename__ = "fraud_alerts"
    __table_args__ = (
        Index("ix_fraud_alerts_status_risk", "alert_status", "risk_score"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("transactions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    prediction_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("prediction_results.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(16), nullable=False)
    alert_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default=AlertStatus.PENDING.value,
        index=True,
    )
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    transaction: Mapped[Transaction] = relationship(back_populates="alert")
    prediction: Mapped[PredictionResult] = relationship(back_populates="alert")
