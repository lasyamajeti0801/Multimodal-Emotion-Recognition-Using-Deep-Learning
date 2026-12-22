"""Core backend configuration and settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven backend settings supporting PostgreSQL and SQLite."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Multimodal Emotion Recognition API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    debug: bool = False

    database_url: str = "sqlite:///./mer_research.db"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8080",
    ]
    benchmark_results_path: str = str(
        Path(__file__).resolve().parents[3] / "experiments" / "results" / "benchmark_summary.json"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
