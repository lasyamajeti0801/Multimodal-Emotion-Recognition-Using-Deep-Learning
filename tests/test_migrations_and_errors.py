"""Tests for Alembic migrations, ExperimentRun DB syncing, and API error handling."""

from __future__ import annotations

import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app


def test_alembic_upgrade_and_downgrade(tmp_path: Path) -> None:
    db_file = tmp_path / "alembic_test.db"
    db_url = f"sqlite:///{db_file}"
    backend_dir = Path(__file__).resolve().parents[1] / "backend"
    cfg = Config(str(backend_dir / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_dir / "alembic"))

    prev = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = db_url
    try:
        from backend.app.core.config import get_settings

        get_settings.cache_clear()
        command.upgrade(cfg, "head")
        eng = create_engine(db_url)
        tables = set(inspect(eng).get_table_names())
        assert {"prediction_records", "experiment_runs"}.issubset(tables)
        eng.dispose()

        command.downgrade(cfg, "base")
        eng2 = create_engine(db_url)
        tables_after = set(inspect(eng2).get_table_names())
        assert "prediction_records" not in tables_after
        assert "experiment_runs" not in tables_after
        eng2.dispose()
    finally:
        if prev is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = prev
        from backend.app.core.config import get_settings

        get_settings.cache_clear()


@pytest.fixture()
def error_client(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'err_test.db'}"
    eng = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=eng)
    TestingSession = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)

    app = create_app()

    def override_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    with TestClient(app) as client:
        yield client
    eng.dispose()


def test_experiment_sync_and_api_error_responses(error_client: TestClient) -> None:
    exp_res = error_client.get("/api/v1/analytics/experiments")
    assert exp_res.status_code == 200
    body = exp_res.json()
    assert body["total"] >= 7
    assert any(r["run_name"] == "controlled_fusion_gated_attention" for r in body["runs"])

    # Corrupt image upload -> 400
    r_bad_img = error_client.post(
        "/api/v1/predict/facial",
        files={"file": ("corrupt.png", b"not-an-image", "image/png")},
    )
    assert r_bad_img.status_code == 400

    # Corrupt audio upload -> 400
    r_bad_aud = error_client.post(
        "/api/v1/predict/speech",
        files={"file": ("corrupt.wav", b"not-audio", "audio/wav")},
    )
    assert r_bad_aud.status_code == 400

    # Empty multimodal -> 400
    r_empty_mm = error_client.post("/api/v1/predict/multimodal", data={"strategy": "attention"})
    assert r_empty_mm.status_code == 400

    # Nonexistent history deletion -> 404
    r_missing = error_client.delete("/api/v1/history/999999")
    assert r_missing.status_code == 404

    # WebSocket invalid payload error recovery
    with error_client.websocket_connect("/api/v1/ws/realtime") as ws:
        ws.send_json({"text": "   "})
        err_msg = ws.receive_json()
        assert err_msg["ok"] is False
        assert "error" in err_msg
