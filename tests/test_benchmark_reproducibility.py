"""Determinism checks for classification report computation."""

from __future__ import annotations

import numpy as np

from ml.common.metrics import compute_classification_metrics
from ml.common.taxonomy import NUM_CLASSES


def test_classification_metrics_are_deterministic_and_sum_to_support() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, NUM_CLASSES, size=70)
    raw = rng.dirichlet(np.ones(NUM_CLASSES), size=70)

    r1 = compute_classification_metrics(y_true, raw)
    r2 = compute_classification_metrics(y_true, raw)
    assert r1.to_dict() == r2.to_dict()
    assert sum(sum(row) for row in r1.confusion_matrix) == 70
    assert 0.0 <= r1.ece <= 1.0
