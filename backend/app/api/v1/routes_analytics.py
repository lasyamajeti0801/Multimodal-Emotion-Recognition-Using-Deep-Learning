"""Analytics and experimental benchmark API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.db.session import get_db
from backend.app.services.analytics_service import (
    get_overview_analytics,
    load_benchmark_results,
    sync_experiment_runs_from_benchmarks,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview")
def analytics_overview(db: Session = Depends(get_db)) -> dict:
    return get_overview_analytics(db)


@router.get("/benchmarks")
def analytics_benchmarks() -> dict:
    return load_benchmark_results()


@router.get("/experiments")
def analytics_experiments(db: Session = Depends(get_db)) -> dict:
    runs = sync_experiment_runs_from_benchmarks(db)
    return {"total": len(runs), "runs": runs}
