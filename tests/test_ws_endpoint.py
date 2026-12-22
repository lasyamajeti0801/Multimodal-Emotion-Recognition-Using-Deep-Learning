"""Integration tests for WebSocket /api/v1/ws/realtime endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_ws_realtime_handles_valid_text_and_invalid_frame() -> None:
    client = TestClient(app)
    with client.websocket_connect("/api/v1/ws/realtime") as ws:
        ws.send_json({"text": "I am delighted by this milestone!", "include_xai": True})
        ok_msg = ws.receive_json()
        assert ok_msg["ok"] is True
        assert ok_msg["data"]["predicted_emotion"] if "predicted_emotion" in ok_msg["data"] else ok_msg["data"]["emotion"]

        ws.send_json({"image_base64": "!!!not-base64!!!"})
        err_msg = ws.receive_json()
        assert err_msg["ok"] is False
        assert err_msg["error"]
