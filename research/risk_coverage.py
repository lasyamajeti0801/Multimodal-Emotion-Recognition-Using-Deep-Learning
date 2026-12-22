"""Selective prediction Risk-Coverage Curve and AURC calculation."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_risk_coverage_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[list[float]],
    coverages: list[float] | None = None,
) -> dict[str, Any]:
    """Compute selective risk (error rate on accepted top-k samples) and AURC."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be non-empty with matching lengths.")

    confs = np.max(yp, axis=1)
    preds = np.argmax(yp, axis=1)
    errors = (preds != yt).astype(np.float64)

    order = np.argsort(-confs)
    sorted_errors = errors[order]
    n = len(yt)

    grid = coverages or [0.2, 0.4, 0.6, 0.8, 1.0]
    points: list[dict[str, float]] = []
    for cov in sorted(set(grid)):
        c = min(1.0, max(1.0 / n, float(cov)))
        k = max(1, int(round(c * n)))
        risk = float(np.mean(sorted_errors[:k]))
        points.append({"coverage": round(c, 3), "risk": round(risk, 4), "selective_accuracy": round(1.0 - risk, 4)})

    aurc = float(np.trapezoid([p["risk"] for p in points], [p["coverage"] for p in points])) if len(points) >= 2 else points[0]["risk"]
    return {"aurc": round(aurc, 5), "curve": points}
