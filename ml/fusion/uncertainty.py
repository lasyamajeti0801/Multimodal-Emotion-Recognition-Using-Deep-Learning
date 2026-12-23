"""Predictive uncertainty and abstention-tier scoring for emotion distributions."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class UncertaintyAssessment:
    """Predictive certainty indicators derived from calibrated probabilities."""

    top_confidence: float
    second_confidence: float
    confidence_margin: float
    normalized_entropy: float
    confidence_tier: str
    should_abstain: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_prediction_uncertainty(
    probabilities: dict[str, float],
    abstain_threshold: float = 0.30,
) -> UncertaintyAssessment:
    """Compute margin, normalized Shannon entropy, and discrete confidence tier."""
    if not probabilities:
        raise ValueError("Probabilities mapping cannot be empty.")

    vals = sorted((max(0.0, float(v)) for v in probabilities.values()), reverse=True)
    total = sum(vals)
    if total <= 1e-12:
        raise ValueError("Probability sum must be positive.")

    probs = [v / total for v in vals]
    top = probs[0]
    second = probs[1] if len(probs) > 1 else 0.0
    margin = top - second

    n_cls = len(probs)
    entropy = -sum(p * math.log(p) for p in probs if p > 1e-12)
    norm_ent = entropy / math.log(n_cls) if n_cls > 1 else 0.0

    if top >= 0.65 and norm_ent <= 0.55:
        tier = "high"
    elif top >= 0.42:
        tier = "moderate"
    else:
        tier = "low"

    return UncertaintyAssessment(
        top_confidence=round(top, 4),
        second_confidence=round(second, 4),
        confidence_margin=round(margin, 4),
        normalized_entropy=round(norm_ent, 4),
        confidence_tier=tier,
        should_abstain=top < abstain_threshold,
    )
