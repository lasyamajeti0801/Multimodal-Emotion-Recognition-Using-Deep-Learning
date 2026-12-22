"""Pydantic v2 request and response schemas for emotion inference, history, and analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TextInferenceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000, description="Input text to classify.")
    include_xai: bool = True
    xai_method: Literal["attention", "occlusion"] = "attention"
    save_history: bool = True


class HistoryItemResponse(BaseModel):
    id: int
    created_at: datetime
    modality: str
    fusion_strategy: str | None
    predicted_emotion: str
    confidence: float
    uncertainty_entropy: float | None
    confidence_tier: str | None
    probabilities: dict[str, float]
    active_modalities: list[str]
    modality_weights: dict[str, float] | None
    xai_summary: str | None
    input_summary: str | None
    latency_ms: float
    source_type: str


class HistoryListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItemResponse]


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    database_connected: bool
    checkpoints: dict[str, bool]
    emotion_labels: list[str]
    benchmarks_available: bool
    extra: dict[str, Any] = Field(default_factory=dict)
