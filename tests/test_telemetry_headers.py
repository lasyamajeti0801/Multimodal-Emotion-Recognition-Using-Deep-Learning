"""Middleware telemetry header propagation tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_request_id_passthrough_and_process_time_header() -> None:
    client = TestClient(app)
    res = client.get("/api/v1/health", headers={"X-Request-ID": "trace-abc-123"})
    assert res.status_code == 200
    assert res.headers.get("X-Request-ID") == "trace-abc-123"
    elapsed = float(res.headers.get("X-Process-Time-Ms", "-1"))
    assert elapsed >= 0.0
