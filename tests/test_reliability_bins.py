"""Unit tests for calibration reliability diagram binning."""

from __future__ import annotations

import numpy as np
import pytest

from ml.training.reliability import compute_reliability_bins


def test_reliability_bins_sum_sample_counts_correctly() -> None:
    y_true = [0, 1, 2, 0]
    y_prob = [
        [0.9, 0.1, 0.0],
        [0.2, 0.8, 0.0],
        [0.6, 0.2, 0.2],
        [0.55, 0.25, 0.20],
    ]
    bins = compute_reliability_bins(y_true, y_prob, n_bins=5)
    assert len(bins) == 5
    assert sum(b["count"] for b in bins) == 4


def test_empty_inputs_raise() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_reliability_bins(np.array([]), np.zeros((0, 3)))
