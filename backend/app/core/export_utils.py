"""Formula-safe CSV serialization helpers for prediction history exports."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable

from backend.app.db.models import PredictionRecord

_DANGEROUS_PREFIXES = ("=", "+", "-", "@")


def sanitize_csv_cell(value: str | None) -> str:
    """Neutralize spreadsheet formula prefixes while keeping normal strings intact."""
    if not value:
        return ""
    text = str(value)
    if text.startswith(_DANGEROUS_PREFIXES):
        return f"'{text}"
    return text


def serialize_predictions_csv(records: Iterable[PredictionRecord]) -> str:
    """Render PredictionRecord objects into an RFC-4180 CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "created_at",
            "modality",
            "fusion_strategy",
            "predicted_emotion",
            "confidence",
            "confidence_tier",
            "latency_ms",
            "source_type",
            "input_summary",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec.id,
                rec.created_at.isoformat() if rec.created_at else "",
                rec.modality,
                rec.fusion_strategy or "",
                rec.predicted_emotion,
                round(float(rec.confidence), 6),
                rec.confidence_tier or "",
                round(float(rec.latency_ms), 2),
                sanitize_csv_cell(rec.source_type),
                sanitize_csv_cell(rec.input_summary),
            ]
        )
    return buf.getvalue()
