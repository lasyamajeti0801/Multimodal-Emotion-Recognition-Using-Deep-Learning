"""Mathematical axiom verification for exact 3-player modality Shapley values."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ml.common.taxonomy import NUM_CLASSES
from ml.fusion.models import GatedAttentionFusionNet
from ml.fusion.shapley_xai import compute_exact_modality_shapley, normalize_shapley_shares


def test_shapley_efficiency_and_null_modality_axioms() -> None:
    torch.manual_seed(0)
    model = GatedAttentionFusionNet(embedding_dim=128, hidden_dim=64, num_heads=4)
    model.eval()

    e_v = torch.randn(1, 128)
    e_a = torch.randn(1, 128)
    e_t = torch.randn(1, 128)
    confs = torch.tensor([[0.8, 0.7, 0.9]], dtype=torch.float32)

    # Full 3-modality efficiency check: sum(phi) == p(full) - 1/7
    mask_full = [1.0, 1.0, 1.0]
    shap = compute_exact_modality_shapley(model, e_v, e_a, e_t, mask_full, confs, target_class=3)
    with torch.no_grad():
        logits, _, _ = model(e_v, e_a, e_t, torch.tensor([mask_full]), confs)
        p_full = float(F.softmax(logits, dim=1)[0, 3].item())
    assert abs(sum(shap.values()) - (p_full - 1.0 / NUM_CLASSES)) < 1e-4

    # Missing speech modality must receive strictly 0.0 Shapley value
    shap_partial = compute_exact_modality_shapley(model, e_v, e_a, e_t, [1.0, 0.0, 1.0], confs, target_class=3)
    assert shap_partial["speech"] == 0.0
    shares = normalize_shapley_shares(shap_partial)
    assert shares["speech"] == 0.0
