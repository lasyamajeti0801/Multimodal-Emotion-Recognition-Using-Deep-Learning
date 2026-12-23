"""Tests for OpenAPI schema completeness, degraded-DB health check, and history pagination."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base
from backend.app.db.repositories import PredictionRepository
from backend.app.db.session import get_db
from backend.app.main import create_app


def test_openapi_schema_exposes_all_v1_routes() -> None:
    app = create_app()
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    expected = {
        "/api/v1/health",
        "/api/v1/datasets",
        "/api/v1/predict/facial",
        "/api/v1/predict/speech",
        "/api/v1/predict/text",
        "/api/v1/predict/multimodal",
        "/api/v1/analytics/overview",
        "/api/v1/analytics/benchmarks",
        "/api/v1/analytics/experiments",
        "/api/v1/history",
        "/api/v1/history/export",
        "/api/v1/history/{record_id}",
    }
    assert expected.issubset(paths)


def test_degraded_health_when_db_unavailable() -> None:
    app = create_app()

    class BrokenSession:
        def execute(self, _stmt):
            raise RuntimeError("Simulated DB outage")

    def broken_db():
        yield BrokenSession()

    app.dependency_overrides[get_db] = broken_db
    with TestClient(app) as client:
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "degraded"
        assert body["database_connected"] is False


def test_history_pagination_and_combined_filters(tmp_path: Path) -> None:
    eng = create_engine(f"sqlite:///{tmp_path / 'pag.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    with Session() as db:
        repo = PredictionRepository(db)
        for i in range(6):
            repo.create(
                {
                    "modality": "text" if i < 4 else "facial",
                    "emotion": "happy" if i % 2 == 0 else "sad",
                    "confidence": 0.8 + i * 0.01,
                    "probabilities": {"happy": 0.8},
                },
                source_type="pag_test",
            )

    app = create_app()

    def override_db():
        with Session() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        r_page = client.get("/api/v1/history?modality=text&limit=2&offset=1")
        assert r_page.status_code == 200
        b = r_page.json()
        assert b["total"] == 4
        assert len(b["items"]) == 2

        r_combo = client.get("/api/v1/history?modality=text&emotion=happy")
        assert r_combo.status_code == 200
        assert r_combo.json()["total"] == 2
    eng.dispose()
