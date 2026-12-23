"""Integration tests for FastAPI root metadata and CORS configuration."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_root_discovery_and_cors_preflight() -> None:
    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200
    body = root.json()
    assert body["docs"] == "/docs"
    assert body["health"] == "/api/v1/health"

    preflight = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"
