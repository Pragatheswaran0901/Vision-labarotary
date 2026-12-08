"""FastAPI application entrypoint for Vision AI Laboratory."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes_dashboard import router as dashboard_router
from app.api.routes_dataset import router as dataset_router
from app.api.routes_evaluation import router as evaluation_router
from app.api.routes_explainability import router as explainability_router
from app.api.routes_health import router as health_router
from app.api.routes_model import router as model_router
from app.api.routes_prediction import router as prediction_router
from app.api.routes_reports import router as reports_router
from app.api.routes_training import router as training_router
from app.api.routes_ws import router as ws_router
from app.core.config import settings
from app.core.database import db
from app.core.logging import get_logger, setup_logging
from app.schemas.common import ErrorResponse
from app.services.websocket_manager import ws_manager

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize persistent storage directories, SQLite database, and telemetry bridge."""
    settings.ensure_directories()
    db.init_db()
    ws_manager.set_event_loop(asyncio.get_running_loop())
    ws_manager.ensure_registered()
    logger.info("Vision AI Laboratory backend initialized (storage=%s)", settings.STORAGE_DIR)
    yield
    logger.info("Vision AI Laboratory backend shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Deep Learning Image Classification & CNN Analysis Platform",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        payload = ErrorResponse(
            error="HTTPException",
            detail=str(exc.detail),
            status_code=exc.status_code,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        payload = ErrorResponse(
            error="ValidationError",
            detail=str(exc.errors()),
            status_code=422,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception: %s", exc)
        payload = ErrorResponse(
            error="InternalServerError",
            detail="An unexpected internal server error occurred.",
            status_code=500,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    app.include_router(health_router)
    app.include_router(dashboard_router)
    app.include_router(dataset_router)
    app.include_router(model_router)
    app.include_router(training_router)
    app.include_router(evaluation_router)
    app.include_router(prediction_router)
    app.include_router(explainability_router)
    app.include_router(reports_router)
    app.include_router(ws_router)
    return app


app = create_app()
