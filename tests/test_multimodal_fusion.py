"""Tests for multimodal fusion models, missing-modality masking, and end-to-end predictor."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.common.taxonomy import EMOTION_LABELS
from ml.fusion.models import DecisionLevelFusion, FeatureConcatFusionNet, GatedAttentionFusionNet
from ml.fusion.predictor import MultimodalFusionPredictor


def test_gated_attention_missing_modality_invariance() -> None:
    model = GatedAttentionFusionNet(embedding_dim=128)
    model.eval()

    e_v = torch.randn(2, 128)
    e_a = torch.randn(2, 128)
    e_t = torch.randn(2, 128)

    # Test all 7 non-empty subsets of {V, A, T}
    subsets = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ]
    for sub in subsets:
        mask = torch.tensor([sub, sub], dtype=torch.float32)
        logits, weights, cross_attn = model(e_v, e_a, e_t, mask)
        assert logits.shape == (2, 7)
        assert weights.shape == (2, 3)
        assert cross_attn.shape == (2, 3, 3)
        assert torch.all(torch.isfinite(logits))
        # Missing modalities must receive exactly 0 weight
        for idx, active in enumerate(sub):
            if active == 0.0:
                assert float(weights[0, idx].item()) == 0.0
        assert abs(float(weights[0].sum().item()) - 1.0) < 1e-4


def test_feature_concat_and_decision_fusion() -> None:
    feat_net = FeatureConcatFusionNet(embedding_dim=128)
    logits = feat_net(
        torch.randn(1, 128),
        torch.randn(1, 128),
        torch.randn(1, 128),
        torch.tensor([[1.0, 0.0, 1.0]]),
    )
    assert logits.shape == (1, 7)

    dec = DecisionLevelFusion()
    p1 = np.array([0.05, 0.05, 0.05, 0.70, 0.05, 0.05, 0.05])
    p2 = np.array([0.10, 0.10, 0.10, 0.40, 0.10, 0.10, 0.10])
    fused, w = dec.fuse([p1, None, p2])
    assert w[1] == 0.0
    assert abs(sum(w) - 1.0) < 1e-4
    assert EMOTION_LABELS[int(np.argmax(fused))] == "happy"


def test_multimodal_predictor_all_subsets() -> None:
    predictor = MultimodalFusionPredictor()
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    wav = 0.25 * np.sin(np.linspace(0, 100, 48000)).astype(np.float32)

    res_full = predictor.predict(image_bgr=img, audio_waveform=wav, text="I am thrilled and delighted!", include_xai=True)
    assert res_full.emotion in EMOTION_LABELS
    assert res_full.active_modalities == ["facial", "speech", "text"]
    assert res_full.missing_modalities == []
    assert set(res_full.strategy_comparison.keys()) == {"gated_attention", "feature_concat", "decision_late"}

    res_text_only = predictor.predict(text="I feel sad and disappointed.")
    assert res_text_only.active_modalities == ["text"]
    assert set(res_text_only.missing_modalities) == {"facial", "speech"}
    assert res_text_only.modality_weights["facial"] == 0.0
    assert res_text_only.modality_weights["speech"] == 0.0

    with pytest.raises(ValueError):
        predictor.predict()
