"""SQLAlchemy ORM models for prediction history and experiment tracking."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.base import Base


class PredictionRecord(Base):
    """Persisted unimodal or multimodal emotion inference event."""

    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        index=True,
    )
    modality: Mapped[str] = mapped_column(String(32), index=True)
    fusion_strategy: Mapped[str | None] = mapped_column(String(48), nullable=True)
    predicted_emotion: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    uncertainty_entropy: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_tier: Mapped[str | None] = mapped_column(String(24), nullable=True)
    probabilities_json: Mapped[dict] = mapped_column(JSON)
    active_modalities_json: Mapped[list] = mapped_column(JSON, default=list)
    modality_weights_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    xai_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_summary: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    source_type: Mapped[str] = mapped_column(String(32), default="api")


class ExperimentRunRecord(Base):
    """Persisted ML experiment evaluation record."""

    __tablename__ = "experiment_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
    )
    run_name: Mapped[str] = mapped_column(String(120), index=True)
    dataset_name: Mapped[str] = mapped_column(String(120))
    model_name: Mapped[str] = mapped_column(String(120))
    accuracy: Mapped[float] = mapped_column(Float)
    macro_f1: Mapped[float] = mapped_column(Float)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    ece: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[dict] = mapped_column(JSON)
