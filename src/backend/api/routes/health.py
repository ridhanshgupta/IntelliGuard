"""Health check endpoint for IntelliGuard FastAPI backend."""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from src.backend.schemas.prediction import HealthResponse
from src.backend.services.scoring_service import FraudScoringService
from src.database.connection import DatabaseManager

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API, model, preprocessor, SHAP, and database readiness",
)
def health_check(request: Request) -> HealthResponse | JSONResponse:
    service: FraudScoringService = request.app.state.scoring_service
    db: DatabaseManager | None = getattr(request.app.state, "db_manager", None)

    health = service.get_health()
    health.database_configured = bool(db is not None and db.configured)
    health.database_connected = bool(db is not None and db.configured and db.check_connection())

    if health.status != "healthy":
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=health.model_dump(),
        )
    return health
