"""Analytics service aggregating real DB prediction stats and exported ML benchmark JSON."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.db.models import PredictionRecord
from ml.common.taxonomy import EMOTION_COLORS, EMOTION_LABELS


def get_overview_analytics(db: Session) -> dict[str, Any]:
    """Compute live database prediction analytics without any fabricated numbers."""
    total = int(db.scalar(select(func.count(PredictionRecord.id))) or 0)
    avg_conf = db.scalar(select(func.avg(PredictionRecord.confidence)))
    avg_lat = db.scalar(select(func.avg(PredictionRecord.latency_ms)))

    records = db.scalars(
        select(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(500)
    ).all()

    emotion_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    for rec in records:
        emotion_counts[rec.predicted_emotion] += 1
        modality_counts[rec.modality] += 1

    emotion_distribution = [
        {
            "emotion": label,
            "count": int(emotion_counts.get(label, 0)),
            "color": EMOTION_COLORS[label],
        }
        for label in EMOTION_LABELS
    ]
    modality_breakdown = [
        {"modality": mod, "count": int(cnt)}
        for mod, cnt in sorted(modality_counts.items())
    ]

    recent = [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat(),
            "modality": r.modality,
            "predicted_emotion": r.predicted_emotion,
            "confidence": round(float(r.confidence), 4),
            "latency_ms": round(float(r.latency_ms), 2),
            "source_type": r.source_type,
        }
        for r in records[:8]
    ]

    return {
        "total_predictions": total,
        "average_confidence": round(float(avg_conf), 4) if avg_conf is not None else None,
        "average_latency_ms": round(float(avg_lat), 2) if avg_lat is not None else None,
        "emotion_distribution": emotion_distribution,
        "modality_breakdown": modality_breakdown,
        "recent_predictions": recent,
    }


def load_benchmark_results() -> dict[str, Any]:
    """Load genuine experimental benchmark results from disk."""
    path = Path(get_settings().benchmark_results_path)
    if not path.exists():
        return {
            "available": False,
            "message": "Benchmark results have not been generated yet. Run `python -m experiments.run_benchmarks`.",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"available": True, **data}
