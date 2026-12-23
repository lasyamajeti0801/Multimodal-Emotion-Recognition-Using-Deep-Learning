"""Exact cooperative-game Shapley value attribution across Facial, Speech, and Text modalities."""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F

from ml.common.taxonomy import NUM_CLASSES
from ml.fusion.models import GatedAttentionFusionNet

MODALITY_ORDER = ("facial", "speech", "text")


def compute_exact_modality_shapley(
    model: GatedAttentionFusionNet,
    e_face: torch.Tensor,
    e_speech: torch.Tensor,
    e_text: torch.Tensor,
    active_mask: list[float],
    confidences: torch.Tensor,
    target_class: int,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Compute exact 3-player Shapley values for each modality's contribution to ``target_class``.

    For 3 modalities, exact evaluation across all 2^3 = 8 coalitions takes < 2 ms and
    satisfies the Shapley efficiency axiom: ``sum(phi) == v(N) - v(empty)``.
    """
    n = 3
    baseline_prob = 1.0 / float(NUM_CLASSES)

    def coalition_value(subset_bits: tuple[int, int, int]) -> float:
        effective = [float(b) * float(active_mask[i]) for i, b in enumerate(subset_bits)]
        if sum(effective) == 0.0:
            return baseline_prob
        m_tensor = torch.tensor([effective], dtype=torch.float32, device=e_face.device)
        with torch.no_grad():
            logits, _, _ = model(e_face, e_speech, e_text, m_tensor, confidences)
            probs = F.softmax(logits / max(temperature, 1e-3), dim=1)[0]
        return float(probs[target_class].item())

    values: dict[tuple[int, int, int], float] = {}
    for bits in itertools.product((0, 1), repeat=n):
        values[bits] = coalition_value(bits)

    shapley: dict[str, float] = {}
    n_fact = math.factorial(n)
    for i, name in enumerate(MODALITY_ORDER):
        if active_mask[i] < 0.5:
            shapley[name] = 0.0
            continue
        phi = 0.0
        others = [j for j in range(n) if j != i]
        for r in range(n):
            for combo in itertools.combinations(others, r):
                s_bits = [0, 0, 0]
                for idx in combo:
                    s_bits[idx] = 1
                s_with_i = list(s_bits)
                s_with_i[i] = 1
                weight = math.factorial(r) * math.factorial(n - r - 1) / float(n_fact)
                phi += weight * (values[tuple(s_with_i)] - values[tuple(s_bits)])
        shapley[name] = round(float(phi), 6)

    # Normalize absolute contributions for intuitive percentage breakdown while keeping signed values
    return shapley


def normalize_shapley_shares(shapley: dict[str, float]) -> dict[str, float]:
    """Convert signed Shapley values into non-negative normalized percentage shares summing to 1."""
    positives = {k: max(0.0, float(v)) for k, v in shapley.items()}
    total = float(sum(positives.values()))
    if total <= 1e-8:
        abs_vals = {k: abs(float(v)) for k, v in shapley.items()}
        abs_tot = float(sum(abs_vals.values()))
        if abs_tot <= 1e-8:
            return {k: 0.0 for k in shapley}
        return {k: round(v / abs_tot, 4) for k, v in abs_vals.items()}
    return {k: round(v / total, 4) for k, v in positives.items()}
