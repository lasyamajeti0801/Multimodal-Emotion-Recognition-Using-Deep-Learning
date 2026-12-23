"""Attention mask and output invariant tests for TextBiGRUAttention."""

from __future__ import annotations

import torch

from ml.common.taxonomy import NUM_CLASSES
from ml.text.model import TextBiGRUAttention


def test_pad_positions_receive_zero_attention_weight() -> None:
    model = TextBiGRUAttention(vocab_size=64, embed_dim=32, hidden_dim=32, embedding_dim=128)
    model.eval()
    token_ids = torch.tensor([[5, 9, 12, 0, 0, 0]], dtype=torch.long)
    logits, emb, attn = model(token_ids, return_details=True)

    assert logits.shape == (1, NUM_CLASSES)
    assert emb.shape == (1, 128)
    assert attn.shape == (1, 6)
    assert float(attn[0, 3:].sum().item()) < 1e-6
    assert torch.isclose(attn[0].sum(), torch.tensor(1.0), atol=1e-5)
