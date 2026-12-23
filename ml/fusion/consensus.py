"""Inter-modal agreement and divergence metrics for multimodal diagnostics."""

from __future__ import annotations

import math
from typing import Any


def _symmetric_kl(p: dict[str, float], q: dict[str, float], eps: float = 1e-8) -> float:
    keys = sorted(set(p.keys()) | set(q.keys()))
    p_vec = [max(float(p.get(k, 0.0)), eps) for k in keys]
    q_vec = [max(float(q.get(k, 0.0)), eps) for k in keys]
    ps, qs = sum(p_vec), sum(q_vec)
    p_vec = [v / ps for v in p_vec]
    q_vec = [v / qs for v in q_vec]
    kl_pq = sum(pi * math.log(pi / qi) for pi, qi in zip(p_vec, q_vec, strict=True))
    kl_qp = sum(qi * math.log(qi / pi) for pi, qi in zip(p_vec, q_vec, strict=True))
    return 0.5 * (kl_pq + kl_qp)


def compute_modality_consensus(
    unimodal_probs: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compute top-label agreement ratio and mean pairwise symmetric KL divergence."""
    active = {k: v for k, v in unimodal_probs.items() if v}
    if len(active) <= 1:
        return {
            "active_count": len(active),
            "unanimous_agreement": True,
            "mean_symmetric_kl": 0.0,
            "pairwise_kl": {},
        }

    top_labels = {m: max(probs, key=lambda lbl: probs[lbl]) for m, probs in active.items()}
    unanimous = len(set(top_labels.values())) == 1

    names = sorted(active.keys())
    pairwise: dict[str, float] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m1, m2 = names[i], names[j]
            pairwise[f"{m1}-{m2}"] = round(_symmetric_kl(active[m1], active[m2]), 4)

    mean_kl = sum(pairwise.values()) / float(len(pairwise)) if pairwise else 0.0
    return {
        "active_count": len(active),
        "unanimous_agreement": unanimous,
        "mean_symmetric_kl": round(mean_kl, 4),
        "pairwise_kl": pairwise,
    }
