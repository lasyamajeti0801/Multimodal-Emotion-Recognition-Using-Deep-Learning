"""Unit tests for leave-one-out token occlusion text explainability."""

from __future__ import annotations

from ml.text.occlusion_xai import compute_token_occlusion_saliency


def test_token_occlusion_highlights_affect_word() -> None:
    def mock_probs(txt: str) -> dict[str, float]:
        if "thrilled" in txt:
            return {"happy": 0.90, "neutral": 0.10}
        return {"happy": 0.20, "neutral": 0.80}

    scores = compute_token_occlusion_saliency(
        "I am thrilled today",
        predict_probs_fn=mock_probs,
        target_emotion="happy",
    )
    assert len(scores) == 4
    by_tok = {item["token"]: item for item in scores}
    assert by_tok["thrilled"]["weight"] > by_tok["today"]["weight"]
    assert abs(sum(item["weight"] for item in scores) - 1.0) < 1e-2


def test_token_occlusion_empty_and_single_token() -> None:
    assert compute_token_occlusion_saliency("   ", lambda _: {"neutral": 1.0}) == []
    single = compute_token_occlusion_saliency("happy", lambda _: {"happy": 0.85})
    assert len(single) == 1
    assert single[0]["weight"] == 1.0
