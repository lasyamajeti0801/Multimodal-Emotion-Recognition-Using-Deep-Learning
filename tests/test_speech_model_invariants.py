"""Model-level shape, simplex, and gradient flow tests for SpeechCNNBiLSTM."""

from __future__ import annotations

import torch

from ml.common.taxonomy import NUM_CLASSES
from ml.speech.model import SpeechCNNBiLSTM


def test_speech_cnn_bilstm_attention_and_gradients() -> None:
    model = SpeechCNNBiLSTM(in_features=115, hidden_dim=64, embedding_dim=128)
    model.train()
    x = torch.randn(2, 115, 40, requires_grad=True)
    logits, emb, attn = model(x, return_details=True)

    assert logits.shape == (2, NUM_CLASSES)
    assert emb.shape == (2, 128)
    assert attn.shape == (2, 20)
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)

    loss = logits.sum()
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum().item()) > 0.0
