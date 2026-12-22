"""Top-k token attribution filtering and XAI ranking agreement utilities."""

from __future__ import annotations

from typing import Any


def top_k_attributions(
    attributions: list[dict[str, Any]],
    k: int = 5,
) -> list[dict[str, Any]]:
    """Return top-k token attributions sorted descending by weight."""
    if k <= 0 or not attributions:
        return []
    ordered = sorted(
        attributions,
        key=lambda item: (-float(item.get("weight", 0.0)), str(item.get("token", ""))),
    )
    return ordered[:k]


def jaccard_topk_agreement(
    attn_scores: list[dict[str, Any]],
    occ_scores: list[dict[str, Any]],
    k: int = 3,
) -> float:
    """Compute top-k Jaccard similarity between Attention and Occlusion token rankings."""
    top_a = {str(x["token"]) for x in top_k_attributions(attn_scores, k=k)}
    top_b = {str(x["token"]) for x in top_k_attributions(occ_scores, k=k)}
    union = top_a | top_b
    if not union:
        return 1.0
    return round(len(top_a & top_b) / float(len(union)), 4)
