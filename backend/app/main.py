"""FastAPI application factory, lifespan DB init, and CORS configuration."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1 import (
    routes_analytics,
    routes_health,
    routes_history,
    routes_predict,
    routes_ws,
)
from backend.app.core.config import get_settings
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
