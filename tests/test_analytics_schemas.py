"""Validation tests for typed Pydantic v2 analytics and dataset response schemas."""

from __future__ import annotations

from backend.app.schemas.analytics import (
    DatasetsListResponse,
    ExperimentRunsListResponse,
    OverviewAnalyticsResponse,
)
from datasets.registry import get_dataset_status


def test_dataset_registry_matches_pydantic_schema() -> None:
    payload = DatasetsListResponse(datasets=get_dataset_status())
    assert len(payload.datasets) == 5
    assert payload.datasets[0].expected_classes > 0


def test_overview_and_experiment_schemas() -> None:
    ov = OverviewAnalyticsResponse(
        total_predictions=1,
        average_confidence=0.9,
        average_latency_ms=12.4,
        emotion_distribution=[{"emotion": "happy", "count": 1, "color": "#f59e0b"}],
        modality_breakdown=[{"modality": "text", "count": 1}],
        recent_predictions=[
            {
                "id": 1,
                "created_at": "2026-12-22T00:00:00Z",
                "modality": "text",
                "predicted_emotion": "happy",
                "confidence": 0.9,
                "latency_ms": 12.4,
                "source_type": "api",
            }
        ],
    )
    assert ov.total_predictions == 1

    exps = ExperimentRunsListResponse(
        total=1,
        runs=[
            {
                "id": 1,
                "created_at": "2026-12-22T00:00:00Z",
                "run_name": "controlled_fusion",
                "dataset_name": "Controlled",
                "model_name": "GatedAttentionFusionNet",
                "accuracy": 1.0,
                "macro_f1": 1.0,
                "roc_auc": 1.0,
                "ece": 0.0167,
            }
        ],
    )
    assert exps.runs[0].accuracy == 1.0
