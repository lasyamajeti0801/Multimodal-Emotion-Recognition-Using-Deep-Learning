"""Unit tests for paired bootstrap Macro-F1 difference CI."""

from __future__ import annotations

import pytest

from research.f1_bootstrap import paired_bootstrap_macro_f1_diff


def test_superior_candidate_produces_positive_delta() -> None:
    y_true = [0, 1, 2, 0, 1, 2] * 10
    base = [0, 0, 2, 0, 0, 2] * 10
    cand = y_true
    res = paired_bootstrap_macro_f1_diff(y_true, base, cand, n_bootstrap=100, seed=42)
    assert res["delta_macro_f1"] > 0.0
    assert res["candidate_significantly_better"] is True


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_macro_f1_diff([0, 1], [0], [0, 1])
