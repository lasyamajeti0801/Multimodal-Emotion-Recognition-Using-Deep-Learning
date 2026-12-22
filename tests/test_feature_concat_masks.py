"""Mask invariance tests for FeatureConcatFusionNet and GatedAttentionFusionNet."""

from __future__ import annotations

import torch

from ml.fusion.models import FeatureConcatFusionNet, GatedAttentionFusionNet


def test_masked_modality_perturbation_invariance() -> None:
    torch.manual_seed(7)
    concat_net = FeatureConcatFusionNet(embedding_dim=128)
    attn_net = GatedAttentionFusionNet(embedding_dim=128, hidden_dim=64, num_heads=4)
    concat_net.eval()
    attn_net.eval()

    e_v = torch.randn(2, 128)
    e_a1 = torch.randn(2, 128)
    e_a2 = torch.randn(2, 128) * 100.0
    e_t = torch.randn(2, 128)
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])

    with torch.no_grad():
        c1 = concat_net(e_v, e_a1, e_t, mask)
        c2 = concat_net(e_v, e_a2, e_t, mask)
        assert torch.allclose(c1, c2, atol=1e-6)

        a1, w1, _ = attn_net(e_v, e_a1, e_t, mask)
        a2, w2, _ = attn_net(e_v, e_a2, e_t, mask)
        assert torch.allclose(a1, a2, atol=1e-6)
        assert torch.all(w1[:, 1] == 0.0)
        assert torch.all(w2[:, 1] == 0.0)
