"""Tests for exact 3-modality Shapley attribution and efficiency axiom."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ml.common.taxonomy import NUM_CLASSES
from ml.fusion.models import GatedAttentionFusionNet
from ml.fusion.shapley_xai import compute_exact_modality_shapley, normalize_shapley_shares


def test_shapley_efficiency_and_missing_modality() -> None:
    torch.manual_seed(42)
    model = GatedAttentionFusionNet(embedding_dim=128)
    model.eval()

    e_v = torch.randn(1, 128)
    e_a = torch.randn(1, 128)
    e_t = torch.randn(1, 128)
    confs = torch.tensor([[0.85, 0.72, 0.64]], dtype=torch.float32)

    full_mask = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
    with torch.no_grad():
        logits, _, _ = model(e_v, e_a, e_t, full_mask, confs)
        probs = F.softmax(logits, dim=1)[0]
    target_cls = int(torch.argmax(probs).item())
    v_full = float(probs[target_cls].item())
    v_empty = 1.0 / float(NUM_CLASSES)

    shap = compute_exact_modality_shapley(
        model, e_v, e_a, e_t, [1.0, 1.0, 1.0], confs, target_class=target_cls
    )
    assert abs(sum(shap.values()) - (v_full - v_empty)) < 1e-4

    shares = normalize_shapley_shares(shap)
    assert abs(sum(shares.values()) - 1.0) < 1e-2

    # Missing speech modality must yield exactly 0.0 Shapley contribution
    shap_no_speech = compute_exact_modality_shapley(
        model, e_v, e_a, e_t, [1.0, 0.0, 1.0], confs, target_class=target_cls
    )
    assert shap_no_speech["speech"] == 0.0
