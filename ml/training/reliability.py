"""Confidence reliability diagram binning for post-hoc calibration analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_reliability_bins(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[list[float]],
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute calibration reliability bins over predicted top probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob must be non-empty with equal sample counts.")

    conf = np.max(yp, axis=1)
    pred = np.argmax(yp, axis=1)
    corr = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        mean_conf = float(np.mean(conf[mask])) if cnt > 0 else 0.0
        acc = float(np.mean(corr[mask])) if cnt > 0 else 0.0
        bins.append(
            {
                "bin_index": i,
                "lower": round(lo, 3),
                "upper": round(hi, 3),
                "count": cnt,
                "mean_confidence": round(mean_conf, 4),
                "empirical_accuracy": round(acc, 4),
                "calibration_gap": round(abs(acc - mean_conf), 4),
            }
        )
    return bins
