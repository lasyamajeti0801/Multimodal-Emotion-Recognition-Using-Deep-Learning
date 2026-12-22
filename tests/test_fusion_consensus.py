"""Unit tests for inter-modal agreement and symmetric KL divergence."""

from __future__ import annotations

from ml.fusion.consensus import compute_modality_consensus


def test_identical_distributions_yield_unanimous_zero_kl() -> None:
    p = {"happy": 0.7, "sad": 0.2, "neutral": 0.1}
    res = compute_modality_consensus({"facial": p, "speech": p, "text": p})
    assert res["unanimous_agreement"] is True
    assert res["mean_symmetric_kl"] == 0.0


def test_conflicting_modalities_increase_divergence() -> None:
    res = compute_modality_consensus({
        "facial": {"happy": 0.9, "angry": 0.1},
        "text": {"happy": 0.05, "angry": 0.95},
    })
    assert res["unanimous_agreement"] is False
    assert res["mean_symmetric_kl"] > 1.0
