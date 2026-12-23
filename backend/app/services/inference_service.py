"""Singleton ML inference service and prediction history persistence."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from sqlalchemy.orm import Session

from backend.app.db.repositories import PredictionRepository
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
    """Persist an inference result via PredictionRepository and return its record ID."""
    record = PredictionRepository(db).create(
        payload=payload,
        source_type=source_type,
        input_summary=input_summary,
    )
    return int(record.id)
