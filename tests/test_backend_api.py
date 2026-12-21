"""Integration tests for FastAPI REST endpoints, SQLAlchemy DB persistence, and WebSocket."""

from __future__ import annotations

import base64
import io
import wave

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.db.base import Base
from backend.app.db.session import get_db
from backend.app.main import create_app


def _make_png_bytes() -> bytes:
    img = np.full((64, 64, 3), 140, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_wav_bytes() -> bytes:
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    sig = (0.3 * np.sin(2 * np.pi * 240 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(sig.tobytes())
    return buf.getvalue()


@pytest.fixture()
def api_client(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'test_api.db'}"
    test_engine = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=test_engine)
    TestingSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)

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
    test_engine.dispose()


def test_health_and_datasets_endpoints(api_client: TestClient) -> None:
    res = api_client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert len(body["emotion_labels"]) == 7

    ds_res = api_client.get("/api/v1/datasets")
    assert ds_res.status_code == 200
    assert len(ds_res.json()["datasets"]) == 5

    bm_res = api_client.get("/api/v1/analytics/benchmarks")
    assert bm_res.status_code == 200
    assert bm_res.json()["available"] is True


def test_unimodal_and_multimodal_predict_and_history_flow(api_client: TestClient) -> None:
    png_bytes = _make_png_bytes()
    wav_bytes = _make_wav_bytes()

    r_face = api_client.post(
        "/api/v1/predict/facial",
        files={"file": ("face.png", png_bytes, "image/png")},
    )
    assert r_face.status_code == 200
    assert r_face.json()["modality"] == "facial"
    assert r_face.json()["gradcam_overlay"].startswith("data:image/png;base64,")

    r_speech = api_client.post(
        "/api/v1/predict/speech",
        files={"file": ("clip.wav", wav_bytes, "audio/wav")},
    )
    assert r_speech.status_code == 200
    assert r_speech.json()["modality"] == "speech"
    assert len(r_speech.json()["mel_preview"]) == 24

    r_text = api_client.post(
        "/api/v1/predict/text",
        json={"text": "I am so excited and happy about this research project!"},
    )
    assert r_text.status_code == 200
    assert r_text.json()["modality"] == "text"
    assert len(r_text.json()["token_attributions"]) > 0

    r_mm = api_client.post(
        "/api/v1/predict/multimodal",
        files={
            "image": ("face.png", png_bytes, "image/png"),
            "audio": ("clip.wav", wav_bytes, "audio/wav"),
        },
        data={"text": "This is wonderful!", "strategy": "attention"},
    )
    assert r_mm.status_code == 200
    mm_body = r_mm.json()
    assert mm_body["modality"] == "multimodal"
    assert mm_body["active_modalities"] == ["facial", "speech", "text"]
    assert "gated_attention" in mm_body["strategy_comparison"]

    hist_res = api_client.get("/api/v1/history")
    assert hist_res.status_code == 200
    hist = hist_res.json()
    assert hist["total"] == 4

    ov_res = api_client.get("/api/v1/analytics/overview")
    assert ov_res.status_code == 200
    assert ov_res.json()["total_predictions"] == 4

    exp_csv = api_client.get("/api/v1/history/export?format=csv")
    assert exp_csv.status_code == 200
    assert "predicted_emotion" in exp_csv.text

    rec_id = hist["items"][0]["id"]
    del_res = api_client.delete(f"/api/v1/history/{rec_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_realtime_websocket_endpoint(api_client: TestClient) -> None:
    png_b64 = base64.b64encode(_make_png_bytes()).decode("ascii")
    with api_client.websocket_connect("/api/v1/ws/realtime") as ws:
        ws.send_json({"image_base64": f"data:image/png;base64,{png_b64}", "include_xai": True})
        msg = ws.receive_json()
        assert msg["ok"] is True
        assert msg["data"]["modality"] == "facial"

        ws.send_json({"image_base64": png_b64, "text": "Happy today!", "strategy": "attention"})
        msg2 = ws.receive_json()
        assert msg2["ok"] is True
        assert msg2["data"]["modality"] == "multimodal"
