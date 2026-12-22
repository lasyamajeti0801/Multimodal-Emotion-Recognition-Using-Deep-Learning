"""REST inference endpoints for Facial, Speech, Text, and Multimodal Emotion Recognition."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.app.db.session import get_db
from backend.app.schemas.emotion import TextInferenceRequest
from backend.app.services.inference_service import get_fusion_predictor, save_prediction_record

router = APIRouter(prefix="/predict", tags=["Inference"])


@router.post("/facial")
async def predict_facial(
    file: UploadFile = File(...),
    include_xai: bool = Form(True),
    save_history: bool = Form(True),
    source_type: str = Form("upload"),
    db: Session = Depends(get_db),
) -> dict:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    predictor = get_fusion_predictor().facial
    try:
        pred = predictor.predict_image_bytes(image_bytes, include_xai=include_xai)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = predictor.to_api_dict(pred)
    if save_history:
        payload["record_id"] = save_prediction_record(
            db,
            payload,
            source_type=source_type,
            input_summary=f"image:{file.filename or 'frame'}",
        )
    return payload


@router.post("/speech")
async def predict_speech(
    file: UploadFile = File(...),
    include_xai: bool = Form(True),
    save_history: bool = Form(True),
    source_type: str = Form("upload"),
    db: Session = Depends(get_db),
) -> dict:
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    predictor = get_fusion_predictor().speech
    try:
        pred = predictor.predict_audio_bytes(audio_bytes, include_xai=include_xai)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = predictor.to_api_dict(pred)
    if save_history:
        payload["record_id"] = save_prediction_record(
            db,
            payload,
            source_type=source_type,
            input_summary=f"audio:{file.filename or 'recording'}",
        )
    return payload


@router.post("/text")
def predict_text(
    req: TextInferenceRequest,
    db: Session = Depends(get_db),
) -> dict:
    predictor = get_fusion_predictor().text
    try:
        pred = predictor.predict(req.text, include_xai=req.include_xai, xai_method=req.xai_method)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = predictor.to_api_dict(pred)
    if req.save_history:
        payload["record_id"] = save_prediction_record(
            db,
            payload,
            source_type="text_input",
            input_summary=req.text[:120],
        )
    return payload


@router.post("/multimodal")
async def predict_multimodal(
    image: UploadFile | None = File(None),
    audio: UploadFile | None = File(None),
    text: str | None = Form(None),
    strategy: str = Form("attention"),
    include_xai: bool = Form(True),
    save_history: bool = Form(True),
    db: Session = Depends(get_db),
) -> dict:
    img_bytes = await image.read() if image is not None else None
    aud_bytes = await audio.read() if audio is not None else None
    if img_bytes == b"":
        img_bytes = None
    if aud_bytes == b"":
        aud_bytes = None

    predictor = get_fusion_predictor()
    try:
        pred = predictor.predict(
            image_bytes=img_bytes,
            audio_bytes=aud_bytes,
            text=text,
            strategy=strategy,
            include_xai=include_xai,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = predictor.to_api_dict(pred)
    if save_history:
        summary_parts = []
        if image is not None and img_bytes:
            summary_parts.append(f"img:{image.filename or 'upload'}")
        if audio is not None and aud_bytes:
            summary_parts.append(f"aud:{audio.filename or 'upload'}")
        if text and text.strip():
            summary_parts.append(f"txt:{text.strip()[:60]}")
        payload["record_id"] = save_prediction_record(
            db,
            payload,
            source_type="multimodal_studio",
            input_summary=" | ".join(summary_parts),
        )
    return payload
