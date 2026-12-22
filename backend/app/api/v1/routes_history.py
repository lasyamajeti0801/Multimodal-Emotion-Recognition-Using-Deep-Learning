"""Prediction history CRUD, filtering, and CSV/JSON export endpoints."""

from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db.models import PredictionRecord
from backend.app.db.session import get_db
from backend.app.schemas.emotion import HistoryItemResponse, HistoryListResponse

router = APIRouter(prefix="/history", tags=["History"])


def _to_schema(rec: PredictionRecord) -> HistoryItemResponse:
    return HistoryItemResponse(
        id=rec.id,
        created_at=rec.created_at,
        modality=rec.modality,
        fusion_strategy=rec.fusion_strategy,
        predicted_emotion=rec.predicted_emotion,
        confidence=round(float(rec.confidence), 4),
        uncertainty_entropy=rec.uncertainty_entropy,
        confidence_tier=rec.confidence_tier,
        probabilities=rec.probabilities_json or {},
        active_modalities=rec.active_modalities_json or [],
        modality_weights=rec.modality_weights_json,
        xai_summary=rec.xai_summary,
        input_summary=rec.input_summary,
        latency_ms=round(float(rec.latency_ms), 2),
        source_type=rec.source_type,
    )


@router.get("", response_model=HistoryListResponse)
def list_history(
    modality: str | None = Query(None),
    emotion: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    stmt = select(PredictionRecord)
    count_stmt = select(func.count(PredictionRecord.id))
    if modality:
        stmt = stmt.where(PredictionRecord.modality == modality)
        count_stmt = count_stmt.where(PredictionRecord.modality == modality)
    if emotion:
        stmt = stmt.where(PredictionRecord.predicted_emotion == emotion)
        count_stmt = count_stmt.where(PredictionRecord.predicted_emotion == emotion)

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        stmt.order_by(PredictionRecord.created_at.desc()).offset(offset).limit(limit)
    ).all()
    return HistoryListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[_to_schema(r) for r in rows],
    )


@router.get("/export")
def export_history(
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
) -> Response:
    rows = db.scalars(select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(1000)).all()
    items = [_to_schema(r).model_dump(mode="json") for r in rows]

    if format == "csv":
        buf = io.StringIO()
        fieldnames = [
            "id",
            "created_at",
            "modality",
            "fusion_strategy",
            "predicted_emotion",
            "confidence",
            "uncertainty_entropy",
            "confidence_tier",
            "latency_ms",
            "source_type",
            "input_summary",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            writer.writerow({k: item.get(k) for k in fieldnames})
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=emotion_history.csv"},
        )

    return Response(
        content=json.dumps(items, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=emotion_history.json"},
    )


@router.delete("/{record_id}")
def delete_history_item(record_id: int, db: Session = Depends(get_db)) -> dict:
    rec = db.get(PredictionRecord, record_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Prediction record {record_id} not found.")
    db.delete(rec)
    db.commit()
    return {"deleted": True, "id": record_id}
