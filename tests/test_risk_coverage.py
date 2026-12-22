"""Unit tests for Risk-Coverage Curve and AURC evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from research.risk_coverage import compute_risk_coverage_curve


def test_confident_predictions_have_lower_risk_at_low_coverage() -> None:
    y_true = [0, 1, 0, 1, 0]
    y_prob = [
        [0.95, 0.05],  # correct high conf
        [0.10, 0.90],  # correct high conf
        [0.80, 0.20],  # correct medium conf
        [0.55, 0.45],  # wrong low conf
        [0.48, 0.52],  # wrong lowest conf
    ]
    res = compute_risk_coverage_curve(y_true, y_prob)
    assert res["curve"][0]["risk"] == 0.0
    assert res["curve"][-1]["risk"] == 0.4
    assert res["aurc"] >= 0.0


def test_empty_arrays_raise() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_risk_coverage_curve(np.array([]), np.zeros((0, 2)))
