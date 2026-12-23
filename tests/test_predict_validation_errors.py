"""Negative-path API validation tests for /api/v1/predict routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_corrupt_uploads_and_empty_multimodal_return_4xx() -> None:
    client = TestClient(app)

    res_multi = client.post("/api/v1/predict/multimodal", data={})
    assert res_multi.status_code in (400, 422)

    res_face = client.post(
        "/api/v1/predict/facial",
        files={"file": ("broken.png", b"not-an-image", "image/png")},
    )
    assert res_face.status_code == 400

    res_speech = client.post(
        "/api/v1/predict/speech",
        files={"file": ("broken.wav", b"not-a-wav", "audio/wav")},
    )
    assert res_speech.status_code == 400
