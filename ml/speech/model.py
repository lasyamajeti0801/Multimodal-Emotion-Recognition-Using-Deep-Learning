"""PyTorch CNN-BiLSTM with Temporal Self-Attention for Speech Emotion Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.common.taxonomy import NUM_CLASSES


class SpeechCNNBiLSTM(nn.Module):
    """Temporal Conv1D + BiLSTM + Attention pooling producing 128-d embeddings and 7 logits."""

    def __init__(
        self,
        in_features: int = 115,
        hidden_dim: int = 96,
        embedding_dim: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.conv_encoder = nn.Sequential(
            nn.Conv1d(in_features, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        attn_dim = hidden_dim * 2
        self.attn = nn.Sequential(
            nn.Linear(attn_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(attn_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(embedding_dim, num_classes),
        )

    def encode_with_attention(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``x`` of shape ``(B, F, T)`` into ``(emb_128, temporal_weights)``."""
        h = self.conv_encoder(x)  # (B, 128, T')
        h = h.transpose(1, 2)  # (B, T', 128)
        seq_out, _ = self.lstm(h)  # (B, T', 2*hidden)
        attn_scores = self.attn(seq_out).squeeze(-1)  # (B, T')
        attn_weights = torch.softmax(attn_scores, dim=1)
        pooled = torch.sum(seq_out * attn_weights.unsqueeze(-1), dim=1)
        emb = self.proj(pooled)
        return emb, attn_weights

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        emb, _ = self.encode_with_attention(x)
        return emb

    def forward(
        self, x: torch.Tensor, return_details: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb, attn_weights = self.encode_with_attention(x)
        logits = self.classifier(emb)
        if return_details:
            return logits, emb, attn_weights
        return logits
