"""Paired bootstrap confidence interval for Macro-F1 improvement between models."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score


def paired_bootstrap_macro_f1_diff(
    y_true: np.ndarray | list[int],
    pred_baseline: np.ndarray | list[int],
    pred_candidate: np.ndarray | list[int],
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate 95% CI for ``Macro-F1(candidate) - Macro-F1(baseline)``."""
    yt = np.asarray(y_true, dtype=np.int64)
    pb = np.asarray(pred_baseline, dtype=np.int64)
    pc = np.asarray(pred_candidate, dtype=np.int64)
    if not (len(yt) == len(pb) == len(pc)) or len(yt) == 0:
        raise ValueError("Input arrays must be non-empty and equal length.")

    point_b = float(f1_score(yt, pb, average="macro", zero_division=0))
    point_c = float(f1_score(yt, pc, average="macro", zero_division=0))
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        f1_b = float(f1_score(yt[idx], pb[idx], average="macro", zero_division=0))
        f1_c = float(f1_score(yt[idx], pc[idx], average="macro", zero_division=0))
        diffs[b] = f1_c - f1_b

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "baseline_macro_f1": round(point_b, 4),
        "candidate_macro_f1": round(point_c, 4),
        "delta_macro_f1": round(point_c - point_b, 4),
        "ci_low_95": round(float(lo), 4),
        "ci_high_95": round(float(hi), 4),
        "candidate_significantly_better": bool(lo > 0.0),
    }
