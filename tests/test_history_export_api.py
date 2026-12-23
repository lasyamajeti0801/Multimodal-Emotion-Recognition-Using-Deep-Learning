"""Integration tests for history export formats and 404 delete semantics."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_history_export_formats_and_delete_404() -> None:
    client = TestClient(app)

    res_csv = client.get("/api/v1/history/export?format=csv")
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.headers.get("content-type", "")

    res_json = client.get("/api/v1/history/export?format=json")
    assert res_json.status_code == 200
    assert isinstance(res_json.json(), list)

    res_missing = client.delete("/api/v1/history/999999999")
    assert res_missing.status_code == 404
