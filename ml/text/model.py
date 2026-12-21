"""PyTorch Bidirectional GRU with Additive Attention for Text Emotion Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.common.taxonomy import NUM_CLASSES


class TextBiGRUAttention(nn.Module):
    """Token embedding + BiGRU + additive attention returning 128-d embedding and token weights."""

    def __init__(
        self,
        vocab_size: int = 8000,
        embed_dim: int = 96,
        hidden_dim: int = 96,
        embedding_dim: int = 128,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        attn_in = hidden_dim * 2
        self.attn = nn.Sequential(
            nn.Linear(attn_in, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(attn_in, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(embedding_dim, num_classes),
        )

    def encode_with_attention(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = token_ids != 0  # (B, L)
        emb_seq = self.drop(self.embedding(token_ids))
        gru_out, _ = self.gru(emb_seq)  # (B, L, 2*hidden)
        scores = self.attn(gru_out).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)
        repr_vec = self.proj(pooled)
        return repr_vec, attn_weights

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        repr_vec, _ = self.encode_with_attention(token_ids)
        return repr_vec

    def forward(
        self, token_ids: torch.Tensor, return_details: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        repr_vec, attn_weights = self.encode_with_attention(token_ids)
        logits = self.classifier(repr_vec)
        if return_details:
            return logits, repr_vec, attn_weights
        return logits
