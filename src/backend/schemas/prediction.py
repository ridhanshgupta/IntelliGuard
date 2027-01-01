"""Pydantic schemas strictly mirroring the IntelliGuard training feature schema.

Exact input schema (30 features, zero invented/arbitrary fields):
    ``Time``, ``V1``–``V28``, ``Amount``
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionInput(BaseModel):
    """Raw incoming payment transaction matching ``creditcard.csv`` features."""

    model_config = ConfigDict(extra="forbid")

    Time: float = Field(
        ...,
        ge=0.0,
        description="Elapsed seconds since the first dataset transaction (>= 0).",
    )
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(
        ...,
        ge=0.0,
        description="Transaction amount in raw dataset units (>= 0).",
    )

    @field_validator("*", mode="after")
    @classmethod
    def ensure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Feature value must be a finite number (not NaN or Inf).")
        return float(value)


class FeatureContribution(BaseModel):
    """Single feature's SHAP attribution toward the predicted fraud probability."""

    rank: int
    feature: str
    raw_value: float | None = None
    preprocessed_value: float
    shap_value: float
    abs_shap_value: float
    direction: Literal["increases_fraud_risk", "decreases_fraud_risk", "neutral"]


class ShapExplanation(BaseModel):
    """Local SHAP explanation payload returned alongside a prediction."""

    supported: bool
    base_value: float | None = None
    shap_sum: float | None = None
    additivity_abs_error: float | None = None
    top_features: list[FeatureContribution] = Field(default_factory=list)
    top_positive_contributors: list[FeatureContribution] = Field(default_factory=list)
    top_negative_contributors: list[FeatureContribution] = Field(default_factory=list)
    note: str | None = None


class PredictionResponse(BaseModel):
    """Fraud scoring response for ``POST /predict``."""

    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_class: Literal[0, 1]
    predicted_label: Literal["LEGITIMATE", "FRAUD"]
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Normalized risk score (0–100) derived as fraud_probability * 100.",
    )
    risk_category: Literal["Low", "Medium", "High"]
    model_run_id: str
    model_family: str
    shap_explanation: ShapExplanation
    persisted: bool = False
    transaction_id: int | None = None
    prediction_id: int | None = None
    alert_id: int | None = None
    alert_status: str | None = None


class HealthResponse(BaseModel):
    """Readiness & artifact status payload for ``GET /health``."""

    status: Literal["healthy", "degraded"]
    service: str
    version: str
    model_loaded: bool
    preprocessor_loaded: bool
    shap_available: bool
    database_configured: bool = False
    database_connected: bool = False
    model_run_id: str | None = None
    model_family: str | None = None
    decision_threshold: float | None = None
    expected_feature_count: int = 30
    detail: str | None = None


class ManualReviewUpdateRequest(BaseModel):
    """Request payload for updating an analyst's manual review status."""

    model_config = ConfigDict(extra="forbid")

    alert_status: Literal[
        "PENDING",
        "UNDER_REVIEW",
        "CONFIRMED_FRAUD",
        "FALSE_POSITIVE",
        "CLEARED",
    ]
    reviewer_notes: str | None = Field(default=None, max_length=2000)


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error: str
    detail: str
