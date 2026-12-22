"""Unit tests for formula-safe CSV prediction history serialization."""

from __future__ import annotations

from datetime import UTC, datetime

from backend.app.core.export_utils import sanitize_csv_cell, serialize_predictions_csv
from backend.app.db.models import PredictionRecord


def test_formula_neutralization_and_csv_rows() -> None:
    assert sanitize_csv_cell("=CMD()") == "'=CMD()"
    assert sanitize_csv_cell("normal_text") == "normal_text"

    rec = PredictionRecord(
        id=7,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        modality="text",
        fusion_strategy=None,
        predicted_emotion="happy",
        confidence=0.9123456,
        probabilities_json={"happy": 0.91},
        active_modalities_json=["text"],
        latency_ms=4.5,
        source_type="api",
        input_summary="=2+2",
    )
    csv_out = serialize_predictions_csv([rec])
    lines = [line.strip() for line in csv_out.strip().splitlines()]
    assert len(lines) == 2
    assert "'=2+2" in lines[1]
    assert "0.912346" in lines[1]
