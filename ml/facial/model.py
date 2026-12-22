"""PyTorch Squeeze-and-Excitation CNN for 7-class Facial Emotion Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.common.taxonomy import NUM_CLASSES


class SEBlock(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class ConvSEBlock(nn.Module):
    """Residual-style convolutional block with BatchNorm, GELU, and SE attention."""

    def __init__(self, in_ch: int, out_ch: int, downsample: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.se = SEBlock(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + residual)
        return self.pool(out)


class FacialSEResNet(nn.Module):
    """Lightweight SE-ResNet producing both 128-d embeddings and 7 emotion logits."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = NUM_CLASSES,
        embedding_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.block1 = ConvSEBlock(in_channels, 32, downsample=True)
        self.block2 = ConvSEBlock(32, 64, downsample=True)
        self.block3 = ConvSEBlock(64, 128, downsample=True)
        self.block4 = ConvSEBlock(128, 192, downsample=False)
        self.target_layer = self.block4.conv2  # Exposed for Grad-CAM explainability

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(192, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(embedding_dim, num_classes),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 128-d facial emotion representation."""
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        h = self.block4(h)
        h = self.pool(h)
        return self.proj(h)

    def forward(
        self, x: torch.Tensor, return_embedding: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits
