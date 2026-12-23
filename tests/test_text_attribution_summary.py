"""Unit tests for token attribution top-k filtering and Jaccard agreement."""

from __future__ import annotations

from ml.text.attribution_summary import jaccard_topk_agreement, top_k_attributions


def test_topk_and_jaccard_agreement() -> None:
    a = [{"token": "amazing", "weight": 0.6}, {"token": "day", "weight": 0.3}, {"token": "today", "weight": 0.1}]
    b = [{"token": "amazing", "weight": 0.7}, {"token": "today", "weight": 0.2}, {"token": "day", "weight": 0.1}]
    top2 = top_k_attributions(a, k=2)
    assert [x["token"] for x in top2] == ["amazing", "day"]
    assert jaccard_topk_agreement(a, b, k=3) == 1.0
    assert jaccard_topk_agreement(a, b, k=2) == round(1 / 3, 4)
