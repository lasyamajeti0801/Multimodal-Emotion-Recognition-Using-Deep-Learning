"""Neural and probabilistic multimodal fusion architectures with missing-modality masking."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.common.taxonomy import NUM_CLASSES


class FeatureConcatFusionNet(nn.Module):
    """Feature-level concatenation fusion over masked 128-d unimodal embeddings."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = NUM_CLASSES, dropout: float = 0.25) -> None:
        super().__init__()
        in_dim = embedding_dim * 3 + 3  # 3 embeddings + 3 availability flags
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, num_classes),
        )

    def forward(
        self,
        e_face: torch.Tensor,
        e_speech: torch.Tensor,
        e_text: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with binary availability ``mask`` of shape ``(B, 3)``."""
        m0 = mask[:, 0:1]
        m1 = mask[:, 1:2]
        m2 = mask[:, 2:3]
        concat = torch.cat([e_face * m0, e_speech * m1, e_text * m2, mask], dim=-1)
        return self.net(concat)


class GatedAttentionFusionNet(nn.Module):
    """Gated Cross-Modal Multi-Head Attention Fusion with missing-modality robustness."""

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj_face = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.proj_speech = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.proj_text = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

        self.modality_type_embed = nn.Parameter(torch.randn(1, 3, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        # Reliability gate takes contextualized representation + unimodal confidence scalar
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, 48),
            nn.Tanh(),
            nn.Linear(48, 1),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        e_face: torch.Tensor,
        e_speech: torch.Tensor,
        e_text: torch.Tensor,
        mask: torch.Tensor,
        confidences: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse available modalities into logits, modality weights ``(B, 3)``, and attention ``(B, 3, 3)``."""
        bsz = e_face.shape[0]
        z_v = self.proj_face(e_face) * mask[:, 0:1]
        z_a = self.proj_speech(e_speech) * mask[:, 1:2]
        z_t = self.proj_text(e_text) * mask[:, 2:3]

        seq = torch.stack([z_v, z_a, z_t], dim=1) + self.modality_type_embed  # (B, 3, D)
        key_padding_mask = mask < 0.5  # True where modality is missing

        # Guard against degenerate all-masked rows
        all_missing = key_padding_mask.all(dim=1)
        if all_missing.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_missing, 0] = False

        attn_out, attn_matrix = self.cross_attn(
            seq,
            seq,
            seq,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        seq = self.norm1(seq + attn_out)
        seq = self.norm2(seq + self.ffn(seq))

        if confidences is None:
            conf_feat = torch.ones((bsz, 3, 1), device=seq.device, dtype=seq.dtype) * 0.5
        else:
            conf_feat = confidences.unsqueeze(-1)

        gate_in = torch.cat([seq, conf_feat], dim=-1)  # (B, 3, D+1)
        gate_logits = self.gate_mlp(gate_in).squeeze(-1)  # (B, 3)
        gate_logits = gate_logits.masked_fill(mask < 0.5, -1e9)
        modality_weights = F.softmax(gate_logits, dim=-1)
        modality_weights = modality_weights * mask
        denom = torch.clamp(modality_weights.sum(dim=-1, keepdim=True), min=1e-8)
        modality_weights = modality_weights / denom

        fused = torch.sum(seq * modality_weights.unsqueeze(-1), dim=1)  # (B, D)
        logits = self.classifier(fused)
        return logits, modality_weights, attn_matrix


class DecisionLevelFusion:
    """Late decision-level fusion over available unimodal probability distributions."""

    def __init__(self, prior_weights: tuple[float, float, float] = (0.34, 0.30, 0.36)) -> None:
        self.prior_weights = np.asarray(prior_weights, dtype=np.float64)

    def fuse(
        self,
        probs_list: list[np.ndarray | None],
        entropy_weighting: bool = True,
    ) -> tuple[np.ndarray, list[float]]:
        """Fuse up to 3 probability vectors ``[p_face, p_speech, p_text]``.

        Missing modalities should be ``None``.
        """
        weights = np.zeros(3, dtype=np.float64)
        valid_probs = []
        for idx, prob in enumerate(probs_list):
            if prob is None:
                valid_probs.append(np.zeros(NUM_CLASSES, dtype=np.float64))
                continue
            p = np.clip(np.asarray(prob, dtype=np.float64), 1e-8, 1.0)
            p /= np.sum(p)
            valid_probs.append(p)
            if entropy_weighting:
                entropy = -float(np.sum(p * np.log(p)))
                max_ent = float(np.log(NUM_CLASSES))
                certainty = max(0.05, 1.0 - (entropy / max_ent))
                weights[idx] = self.prior_weights[idx] * certainty
            else:
                weights[idx] = self.prior_weights[idx]

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-8:
            raise ValueError("At least one active modality is required for decision-level fusion.")
        norm_weights = weights / w_sum

        fused = np.zeros(NUM_CLASSES, dtype=np.float64)
        for idx in range(3):
            fused += norm_weights[idx] * valid_probs[idx]
        fused /= max(float(np.sum(fused)), 1e-8)
        return fused, [round(float(w), 4) for w in norm_weights]
