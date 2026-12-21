"""Singleton ML inference service and prediction history persistence."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from sqlalchemy.orm import Session

from backend.app.db.models import PredictionRecord
from ml.fusion.predictor import MultimodalFusionPredictor


@lru_cache(maxsize=1)
def get_fusion_predictor() -> MultimodalFusionPredictor:
    """Load and cache all unimodal and multimodal models once per worker."""
    return MultimodalFusionPredictor()


def save_prediction_record(
    db: Session,
    payload: dict[str, Any],
    source_type: str = "api",
    input_summary: str | None = None,
) -> int:
    """Persist an inference result in SQLAlchemy and return its record ID."""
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
    db.add(record)
    db.commit()
    db.refresh(record)
    return int(record.id)
