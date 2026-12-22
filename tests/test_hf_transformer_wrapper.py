"""Unit tests for HFTransformerEmotionWrapper label mapping and attention normalization."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ml.common.taxonomy import EMOTION_LABELS
from ml.text.transformer_model import HFTransformerEmotionWrapper


def test_hf_wrapper_label_mapping_and_attention_normalization() -> None:
    wrapper = HFTransformerEmotionWrapper.__new__(HFTransformerEmotionWrapper)
    wrapper.model_name = "mock-distilroberta"
    wrapper.id2label = {
        0: "anger",
        1: "disgust",
        2: "fear",
        3: "joy",
        4: "neutral",
        5: "sadness",
        6: "surprise",
    }

    class MockTokenizer:
        def __call__(self, _text: str, **_kwargs):
            return {"input_ids": torch.tensor([[0, 10, 20, 2]])}

        def convert_ids_to_tokens(self, _ids):
            return ["<s>", "Ġthrilled", "Ġtoday", "</s>"]

    class MockModel:
        def __call__(self, **_inputs):
            logits = torch.tensor([[0.1, 0.1, 0.1, 4.0, 0.2, 0.1, 0.1]])
            attn = torch.ones((1, 2, 4, 4))
            hidden = torch.randn((1, 4, 128))
            return SimpleNamespace(logits=logits, attentions=(attn,), hidden_states=(hidden,))

    wrapper.tokenizer = MockTokenizer()
    wrapper.model = MockModel()

    out = wrapper.predict("thrilled today")
    assert set(out["probabilities"].keys()) == set(EMOTION_LABELS)
    assert out["probabilities"]["happy"] > 0.7
    assert len(out["embedding"]) == 128
    assert [t["token"] for t in out["token_attributions"]] == ["thrilled", "today"]
