"""Statistical significance testing (paired bootstrap CIs & McNemar's test) on real predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BootstrapCIResult:
    metric_name: str
    point_estimate: float
    ci_low_95: float
    ci_high_95: float
    n_samples: int
    n_bootstrap: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_bootstrap_accuracy_ci(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> BootstrapCIResult:
    """Compute non-parametric percentile 95% CI for classification accuracy."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length.")

    correct = (yt == yp).astype(np.float64)
    point = float(np.mean(correct))
    rng = np.random.default_rng(seed)
    n = len(correct)
    boot_scores = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_scores[b] = float(np.mean(correct[idx]))

    lo, hi = np.percentile(boot_scores, [2.5, 97.5])
    return BootstrapCIResult(
        metric_name="accuracy",
        point_estimate=round(point, 4),
        ci_low_95=round(float(lo), 4),
        ci_high_95=round(float(hi), 4),
        n_samples=n,
        n_bootstrap=n_bootstrap,
    )


def exact_mcnemar_test(
    y_true: np.ndarray | list[int],
    pred_a: np.ndarray | list[int],
    pred_b: np.ndarray | list[int],
) -> dict[str, Any]:
    """Compute exact two-sided binomial McNemar test comparing two classifiers on the same split."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    if not (len(yt) == len(pa) == len(pb)) or len(yt) == 0:
        raise ValueError("All prediction arrays must be non-empty and have equal length.")

    ca = pa == yt
    cb = pb == yt
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n_disc = n01 + n10

    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n01, n10)
        tail = sum(comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)

    return {
        "n_samples": int(len(yt)),
        "a_only_correct": n10,
        "b_only_correct": n01,
        "discordant_pairs": n_disc,
        "p_value": round(float(p_val), 6),
        "significant_at_0_05": bool(p_val < 0.05),
    }
