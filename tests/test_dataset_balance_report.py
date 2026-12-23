"""Unit tests for dataset class-balance entropy diagnostics."""

from __future__ import annotations

from datasets.balance_report import analyze_class_balance, format_balance_warnings
from ml.common.taxonomy import EMOTION_LABELS


def test_uniform_distribution_has_max_entropy() -> None:
    uniform = {lbl: 50 for lbl in EMOTION_LABELS}
    summary = analyze_class_balance(uniform)
    assert summary.total_samples == 350
    assert summary.imbalance_ratio == 1.0
    assert summary.normalized_entropy == 1.0
    assert format_balance_warnings(summary) == []


def test_skewed_distribution_triggers_warnings() -> None:
    skewed = {"happy": 100, "sad": 10}
    summary = analyze_class_balance(skewed)
    assert summary.imbalance_ratio == 10.0
    assert summary.active_classes == 2
    warnings = format_balance_warnings(summary, max_ratio=4.0)
    assert any("Missing emotion classes" in w for w in warnings)
    assert any("High class imbalance" in w for w in warnings)
