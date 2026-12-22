"""SQLAlchemy 2.0 repository classes encapsulating database queries and persistence."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db.models import ExperimentRunRecord, PredictionRecord


class PredictionRepository:
    """Data-access layer for PredictionRecord rows."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        payload: dict[str, Any],
        source_type: str = "api",
        input_summary: str | None = None,
    ) -> PredictionRecord:
        modality = str(payload.get("modality", "unknown"))
        active_mods = payload.get("active_modalities") or [modality]
        record = PredictionRecord(
            modality=modality,
            fusion_strategy=payload.get("fusion_strategy"),
            predicted_emotion=str(payload["emotion"]),
            confidence=float(payload["confidence"]),
            uncertainty_entropy=payload.get("uncertainty_entropy"),
            confidence_tier=payload.get("confidence_tier"),
            probabilities_json=dict(payload.get("probabilities", {})),
            active_modalities_json=list(active_mods),
            modality_weights_json=payload.get("modality_weights"),
            xai_summary=payload.get("explanation_summary"),
            input_summary=(input_summary[:250] if input_summary else None),
            latency_ms=float(payload.get("latency_ms", 0.0)),
            source_type=source_type,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def list_filtered(
        self,
        modality: str | None = None,
        emotion: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[PredictionRecord]]:
        stmt = select(PredictionRecord)
        count_stmt = select(func.count(PredictionRecord.id))
        if modality:
            stmt = stmt.where(PredictionRecord.modality == modality)
            count_stmt = count_stmt.where(PredictionRecord.modality == modality)
        if emotion:
            stmt = stmt.where(PredictionRecord.predicted_emotion == emotion)
            count_stmt = count_stmt.where(PredictionRecord.predicted_emotion == emotion)

        total = int(self.db.scalar(count_stmt) or 0)
        rows = list(
            self.db.scalars(
                stmt.order_by(PredictionRecord.created_at.desc()).offset(offset).limit(limit)
            ).all()
        )
        return total, rows

    def delete_by_id(self, record_id: int) -> bool:
        rec = self.db.get(PredictionRecord, record_id)
        if rec is None:
            return False
        self.db.delete(rec)
        self.db.commit()
        return True


class ExperimentRunRepository:
    """Data-access layer for ExperimentRunRecord rows."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def list_all(self) -> list[ExperimentRunRecord]:
        return list(self.db.scalars(select(ExperimentRunRecord).order_by(ExperimentRunRecord.id.asc())).all())
