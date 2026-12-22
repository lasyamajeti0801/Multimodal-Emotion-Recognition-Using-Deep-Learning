"""Class distribution entropy and imbalance diagnostics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ml.common.taxonomy import EMOTION_LABELS


@dataclass(frozen=True)
class ClassBalanceSummary:
    """Quantitative balance metrics across the 7 emotion classes."""

    total_samples: int
    active_classes: int
    majority_class: str | None
    minority_class: str | None
    imbalance_ratio: float
    normalized_entropy: float
    per_class_share: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def analyze_class_balance(distribution: dict[str, int]) -> ClassBalanceSummary:
    """Compute imbalance ratio and normalized Shannon entropy in [0, 1]."""
    ordered = {lbl: max(0, int(distribution.get(lbl, 0))) for lbl in EMOTION_LABELS}
    total = sum(ordered.values())
    if total == 0:
        return ClassBalanceSummary(
            total_samples=0,
            active_classes=0,
            majority_class=None,
            minority_class=None,
            imbalance_ratio=0.0,
            normalized_entropy=0.0,
            per_class_share={lbl: 0.0 for lbl in EMOTION_LABELS},
        )

    shares = {lbl: round(cnt / total, 4) for lbl, cnt in ordered.items()}
    nonzero = [(lbl, cnt) for lbl, cnt in ordered.items() if cnt > 0]
    maj = max(nonzero, key=lambda kv: kv[1])
    min_pos = min(nonzero, key=lambda kv: kv[1])
    ratio = round(maj[1] / min_pos[1], 4)

    entropy = -sum((cnt / total) * math.log2(cnt / total) for _, cnt in nonzero)
    max_entropy = math.log2(len(EMOTION_LABELS))
    norm_entropy = round(entropy / max_entropy, 4) if max_entropy > 0 else 0.0

    return ClassBalanceSummary(
        total_samples=total,
        active_classes=len(nonzero),
        majority_class=maj[0],
        minority_class=min_pos[0],
        imbalance_ratio=ratio,
        normalized_entropy=norm_entropy,
        per_class_share=shares,
    )


def format_balance_warnings(summary: ClassBalanceSummary, max_ratio: float = 4.0) -> list[str]:
    """Generate actionable warnings for skewed or missing emotion classes."""
    warnings: list[str] = []
    if summary.total_samples == 0:
        return ["Dataset has zero valid samples."]
    if summary.active_classes < len(EMOTION_LABELS):
        missing = [lbl for lbl, share in summary.per_class_share.items() if share == 0.0]
        warnings.append(f"Missing emotion classes: {', '.join(missing)}")
    if summary.imbalance_ratio > max_ratio:
        warnings.append(
            f"High class imbalance ratio ({summary.imbalance_ratio:.2f}x between "
            f"{summary.majority_class} and {summary.minority_class}); enable inverse-frequency class weights."
        )
    return warnings
