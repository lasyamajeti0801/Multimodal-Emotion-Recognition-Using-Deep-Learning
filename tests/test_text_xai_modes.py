"""Tests for attention vs leave-one-out occlusion XAI modes in TextEmotionPredictor."""

from __future__ import annotations

from ml.text.predictor import TextEmotionPredictor


def test_text_predictor_attention_and_occlusion_modes() -> None:
    predictor = TextEmotionPredictor(try_hf_transformer=False)
    sample = "I am genuinely thrilled and grateful for this wonderful outcome!"

    pred_attn = predictor.predict(sample, include_xai=True, xai_method="attention")
    pred_occ = predictor.predict(sample, include_xai=True, xai_method="occlusion")

    assert pred_attn.emotion == pred_occ.emotion
    assert len(pred_attn.token_attributions) > 0
    assert len(pred_occ.token_attributions) > 0
    assert "delta" in pred_occ.token_attributions[0]
