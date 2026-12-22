"""Unit tests for multimodal uncertainty and abstention policy helpers."""

from __future__ import annotations

import pytest

from ml.fusion.uncertainty import assess_prediction_uncertainty


def test_confident_prediction_classified_high_tier() -> None:
    probs = {
        "happy": 0.85,
        "neutral": 0.05,
        "sad": 0.02,
        "angry": 0.02,
        "fear": 0.02,
        "disgust": 0.02,
        "surprise": 0.02,
    }
    res = assess_prediction_uncertainty(probs)
    assert res.confidence_tier == "high"
    assert res.should_abstain is False
    assert res.confidence_margin == 0.8


def test_uniform_distribution_triggers_low_tier_and_abstention() -> None:
    uniform = {lbl: 1.0 / 7.0 for lbl in ("a", "b", "c", "d", "e", "f", "g")}
    res = assess_prediction_uncertainty(uniform, abstain_threshold=0.25)
    assert res.confidence_tier == "low"
    assert res.should_abstain is True
    assert res.normalized_entropy == 1.0


def test_empty_probabilities_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        assess_prediction_uncertainty({})
