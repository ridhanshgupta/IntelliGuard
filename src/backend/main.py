"""FastAPI application factory for IntelliGuard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.backend.api.routes import health, predict, transactions
from src.backend.services.scoring_service import FraudScoringService
from src.config.settings import Settings, get_settings
from src.database.connection import DatabaseConfigError, DatabaseManager
from src.utils.exceptions import ModelNotLoadedError, PredictionError

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    scoring_service: FraudScoringService | None = None,
    db_manager: DatabaseManager | None = None,
) -> FastAPI:
    """Create and configure the IntelliGuard FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if scoring_service is not None:
            app.state.scoring_service = scoring_service
        else:
            service = FraudScoringService(cfg)
            service.load_artifacts()
            app.state.scoring_service = service

        managed_db = db_manager
        owns_db = db_manager is None
        if managed_db is None:
            managed_db = DatabaseManager()
            managed_db.initialize(create_tables=False)
        app.state.db_manager = managed_db

        try:
            yield
        finally:
            if owns_db and managed_db is not None:
                managed_db.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Real-time payment fraud detection API serving IntelliGuard's trained "
            "ML classifier, preprocessing pipeline, 0–100 risk scoring, and SHAP "
            "local explanations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["*"],
    )

    # --- Global Exception Handlers ---
    @app.exception_handler(DatabaseConfigError)
    async def handle_db_config_error(
        _request: Request, exc: DatabaseConfigError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "database_unavailable", "detail": str(exc)},
        )

    @app.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(
        _request: Request, exc: ModelNotLoadedError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "model_not_loaded", "detail": str(exc)},
        )

    @app.exception_handler(PredictionError)
    async def handle_prediction_error(
        _request: Request, exc: PredictionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "prediction_error", "detail": str(exc)},
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(
        _request: Request, exc: ValueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "invalid_input", "detail": str(exc)},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "detail": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected internal error occurred.",
            },
        )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(transactions.router)
    return app


app = create_app()
