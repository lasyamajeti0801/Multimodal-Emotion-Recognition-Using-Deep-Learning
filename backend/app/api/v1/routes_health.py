"""Health, model readiness, and dataset status endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.session import get_db
from backend.app.schemas.analytics import DatasetsListResponse
from backend.app.schemas.emotion import HealthResponse
from backend.app.services.inference_service import get_fusion_predictor
from datasets.registry import get_dataset_status
from ml.common.taxonomy import EMOTION_LABELS

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    predictor = get_fusion_predictor()
    checkpoints = {
        "facial": predictor.facial.checkpoint_loaded,
        "speech": predictor.speech.checkpoint_loaded,
        "text": predictor.text.checkpoint_loaded,
        "fusion_attention": predictor.checkpoint_loaded,
    }
    bench_ok = Path(settings.benchmark_results_path).exists()

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        database_connected=db_ok,
        checkpoints=checkpoints,
        emotion_labels=EMOTION_LABELS,
        benchmarks_available=bench_ok,
        extra={"device": str(predictor.device)},
    )


@router.get("/datasets", response_model=DatasetsListResponse)
def list_datasets() -> dict:
    return {"datasets": get_dataset_status()}
