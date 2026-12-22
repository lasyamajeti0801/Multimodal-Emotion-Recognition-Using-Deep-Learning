"""Leave-one-out token occlusion attribution for Text Emotion Recognition XAI."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ml.text.preprocessor import clean_text


def compute_token_occlusion_saliency(
    text: str,
    predict_probs_fn: Callable[[str], dict[str, float]],
    target_emotion: str | None = None,
    max_tokens: int = 32,
) -> list[dict[str, Any]]:
    """Measure per-token importance via probability drop when each token is occluded."""
    cleaned = clean_text(text)
    tokens = cleaned.split()[:max_tokens]
    if not tokens:
        return []

    base_probs = predict_probs_fn(cleaned)
    target = target_emotion or max(base_probs, key=lambda k: base_probs[k])
    base_score = float(base_probs.get(target, 0.0))

    if len(tokens) == 1:
        return [{"token": tokens[0], "delta": round(base_score, 4), "weight": 1.0}]

    deltas: list[float] = []
    for idx in range(len(tokens)):
        occluded_text = " ".join(tok for j, tok in enumerate(tokens) if j != idx)
        occ_probs = predict_probs_fn(occluded_text)
        drop = max(0.0, base_score - float(occ_probs.get(target, 0.0)))
        deltas.append(drop)

    total = float(sum(deltas))
    if total <= 1e-8:
        uniform = round(1.0 / len(tokens), 4)
        return [{"token": tok, "delta": 0.0, "weight": uniform} for tok in tokens]

    return [
        {
            "token": tok,
            "delta": round(d, 4),
            "weight": round(d / total, 4),
        }
        for tok, d in zip(tokens, deltas, strict=True)
    ]
