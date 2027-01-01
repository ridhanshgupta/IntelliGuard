"""Transaction history, high-risk alerts, and manual review endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status

from src.backend.schemas.prediction import ErrorResponse, ManualReviewUpdateRequest
from src.database.connection import DatabaseConfigError, DatabaseManager
from src.database.crud import (
    fetch_high_risk_transactions,
    fetch_transaction_by_id,
    fetch_transaction_history,
    get_database_summary_stats,
    update_manual_review_status,
)

router = APIRouter(prefix="/transactions", tags=["Transactions & Alerts"])


def _require_db(request: Request) -> DatabaseManager:
    db: DatabaseManager | None = getattr(request.app.state, "db_manager", None)
    if db is None or not db.configured:
        raise DatabaseConfigError(
            "PostgreSQL database is not configured. Set DATABASE_URL or POSTGRES_* environment variables."
        )
    return db


@router.get(
    "",
    responses={503: {"model": ErrorResponse}},
    summary="Fetch paginated transaction & prediction history",
)
def get_transaction_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    risk_category: Literal["Low", "Medium", "High"] | None = Query(default=None),
    predicted_class: Literal[0, 1] | None = Query(default=None),
    alert_status: Literal[
        "PENDING", "UNDER_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE", "CLEARED"
    ] | None = Query(default=None),
) -> dict[str, Any]:
    db = _require_db(request)
    with db.session_scope() as session:
        items = fetch_transaction_history(
            session=session,
            limit=limit,
            offset=offset,
            risk_category=risk_category,
            predicted_class=predicted_class,
            alert_status=alert_status,
        )
    return {"count": len(items), "limit": limit, "offset": offset, "items": items}


@router.get(
    "/high-risk",
    responses={503: {"model": ErrorResponse}},
    summary="Fetch high-risk transactions ordered by risk score",
)
def get_high_risk_transactions(
    request: Request,
    min_risk_score: float = Query(default=70.0, ge=0.0, le=100.0),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    db = _require_db(request)
    with db.session_scope() as session:
        items = fetch_high_risk_transactions(
            session=session,
            min_risk_score=min_risk_score,
            limit=limit,
            offset=offset,
        )
    return {
        "count": len(items),
        "min_risk_score": min_risk_score,
        "limit": limit,
        "offset": offset,
        "items": items,
    }


@router.get(
    "/summary",
    responses={503: {"model": ErrorResponse}},
    summary="Fetch aggregated database KPI summary statistics",
)
def get_summary_stats(request: Request) -> dict[str, Any]:
    db = _require_db(request)
    with db.session_scope() as session:
        return get_database_summary_stats(session)


@router.get(
    "/{transaction_id}",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Fetch single transaction detail with features, SHAP & alert status",
)
def get_transaction_detail(transaction_id: int, request: Request) -> dict[str, Any]:
    db = _require_db(request)
    with db.session_scope() as session:
        record = fetch_transaction_by_id(session, transaction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transaction {transaction_id} not found.",
        )
    return record


@router.patch(
    "/{transaction_id}/review",
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Update manual analyst review status for a transaction alert",
)
def patch_manual_review(
    transaction_id: int,
    payload: ManualReviewUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    db = _require_db(request)
    try:
        with db.session_scope() as session:
            return update_manual_review_status(
                session=session,
                transaction_id=transaction_id,
                new_status=payload.alert_status,
                reviewer_notes=payload.reviewer_notes,
            )
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
