"""WebSocket endpoint for real-time webcam + optional text/audio multimodal streaming."""

from __future__ import annotations

import base64

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.db.session import SessionLocal
from backend.app.services.inference_service import get_fusion_predictor, save_prediction_record

router = APIRouter(tags=["Realtime"])


def _decode_base64_payload(data_str: str) -> bytes:
    if "," in data_str:
        data_str = data_str.split(",", 1)[1]
    return base64.b64decode(data_str)


@router.websocket("/ws/realtime")
async def realtime_emotion_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    predictor = get_fusion_predictor()

    try:
        while True:
            message = await websocket.receive_json()
            image_b64 = message.get("image_base64")
            audio_b64 = message.get("audio_base64")
            text_val = message.get("text")
            strategy = str(message.get("strategy", "attention"))
            include_xai = bool(message.get("include_xai", True))
            save_history = bool(message.get("save_history", False))

            try:
                img_bytes = _decode_base64_payload(image_b64) if image_b64 else None
                aud_bytes = _decode_base64_payload(audio_b64) if audio_b64 else None

                if img_bytes and not aud_bytes and not (text_val and str(text_val).strip()):
                    f_pred = predictor.facial.predict_image_bytes(img_bytes, include_xai=include_xai)
                    payload = predictor.facial.to_api_dict(f_pred)
                else:
                    m_pred = predictor.predict(
                        image_bytes=img_bytes,
                        audio_bytes=aud_bytes,
                        text=text_val,
                        strategy=strategy,
                        include_xai=include_xai,
                    )
                    payload = predictor.to_api_dict(m_pred)

                if save_history:
                    db = SessionLocal()
                    try:
                        payload["record_id"] = save_prediction_record(
                            db,
                            payload,
                            source_type="websocket_realtime",
                            input_summary="realtime_stream",
                        )
                    finally:
                        db.close()

                await websocket.send_json({"ok": True, "data": payload})
            except Exception as exc:
                await websocket.send_json({"ok": False, "error": str(exc)})
    except WebSocketDisconnect:
        return
