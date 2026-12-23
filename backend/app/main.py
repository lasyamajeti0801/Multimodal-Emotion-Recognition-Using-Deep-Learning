"""FastAPI application factory, lifespan DB init, and CORS configuration."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1 import (
    routes_analytics,
    routes_health,
    routes_history,
    routes_predict,
    routes_ws,
)
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.db.session import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Research-oriented Multimodal Emotion Recognition API (Facial, Speech, Text, Attention Fusion).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    logger = configure_logging()

    @app.middleware("http")
    async def request_telemetry_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.info("%s %s status=%s time_ms=%.2f req_id=%s", request.method, request.url.path, response.status_code, elapsed_ms, req_id)
        return response

    prefix = settings.api_prefix
    app.include_router(routes_health.router, prefix=prefix)
    app.include_router(routes_predict.router, prefix=prefix)
    app.include_router(routes_analytics.router, prefix=prefix)
    app.include_router(routes_history.router, prefix=prefix)
    app.include_router(routes_ws.router, prefix=prefix)

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": f"{prefix}/health",
        }

    return app


app = create_app()
