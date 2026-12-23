"""Tests for request correlation ID and latency headers in FastAPI middleware."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import create_app


def test_request_id_and_process_time_headers() -> None:
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/", headers={"X-Request-ID": "req-mer-123"})
        assert res.status_code == 200
        assert res.headers.get("X-Request-ID") == "req-mer-123"
        assert "X-Process-Time-Ms" in res.headers
        assert float(res.headers["X-Process-Time-Ms"]) >= 0.0

        res_auto = client.get("/")
        assert res_auto.status_code == 200
        assert len(res_auto.headers.get("X-Request-ID", "")) >= 8
