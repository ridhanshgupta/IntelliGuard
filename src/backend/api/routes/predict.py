"""Real-time transaction fraud prediction endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request

from src.backend.schemas.prediction import (
    ErrorResponse,
    PredictionResponse,
    TransactionInput,
)
from src.backend.services.scoring_service import FraudScoringService
from src.database.connection import DatabaseManager
from src.database.crud import save_transaction_prediction

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input data."},
        422: {"description": "Request validation failed."},
        500: {"model": ErrorResponse, "description": "Internal scoring failure."},
        503: {"model": ErrorResponse, "description": "Model or preprocessor unavailable."},
    },
    summary="Score a payment transaction and return risk & SHAP explanation",
)
def predict_transaction(
    transaction: TransactionInput,
    request: Request,
    include_shap: bool = Query(
        default=True,
        description="Include local SHAP feature attributions when supported.",
    ),
    top_n: int = Query(
        default=5,
        ge=1,
        le=30,
        description="Number of top contributing features to return.",
    ),
    persist: bool = Query(
        default=True,
        description="Persist transaction, prediction, and fraud alert if database is configured.",
    ),
) -> PredictionResponse:
    service: FraudScoringService = request.app.state.scoring_service
    response = service.predict(
        transaction=transaction,
        include_shap=include_shap,
        top_n=top_n,
    )

    db: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    if persist and db is not None and db.configured:
        try:
            with db.session_scope() as session:
                saved = save_transaction_prediction(
                    session=session,
                    transaction_data=transaction.model_dump(),
                    prediction_data=response.model_dump(),
                )
            response.persisted = True
            response.transaction_id = saved["transaction_id"]
            response.prediction_id = saved["prediction_id"]
            response.alert_id = saved["alert_id"]
            response.alert_status = saved["alert_status"]
        except Exception as exc:
            logger.warning("Prediction scored but DB persistence failed: %s", exc)
    return response
