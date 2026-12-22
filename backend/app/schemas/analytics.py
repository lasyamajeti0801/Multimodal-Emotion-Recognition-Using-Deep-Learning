"""Typed Pydantic v2 response contracts for analytics, experiments, and dataset endpoints."""

from __future__ import annotations

from pydantic import BaseModel


class EmotionDistributionItem(BaseModel):
    emotion: str
    count: int
    color: str


class ModalityBreakdownItem(BaseModel):
    modality: str
    count: int


class RecentPredictionItem(BaseModel):
    id: int
    created_at: str
    modality: str
    predicted_emotion: str
    confidence: float
    latency_ms: float
    source_type: str


class OverviewAnalyticsResponse(BaseModel):
    total_predictions: int
    average_confidence: float | None
    average_latency_ms: float | None
    emotion_distribution: list[EmotionDistributionItem]
    modality_breakdown: list[ModalityBreakdownItem]
    recent_predictions: list[RecentPredictionItem]


class ExperimentRunSummary(BaseModel):
    id: int
    created_at: str
    run_name: str
    dataset_name: str
    model_name: str
    accuracy: float
    macro_f1: float
    roc_auc: float | None
    ece: float | None


class ExperimentRunsListResponse(BaseModel):
    total: int
    runs: list[ExperimentRunSummary]


class DatasetStatusItem(BaseModel):
    key: str
    name: str
    modalities: list[str]
    license_info: str
    source_url: str
    raw_subdir: str
    expected_classes: int
    citation_note: str
    splitting_strategy: str
    local_path: str
    is_present_locally: bool
    local_file_count: int


class DatasetsListResponse(BaseModel):
    datasets: list[DatasetStatusItem]
