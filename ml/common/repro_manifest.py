"""Capture environment and seed metadata for reproducible ML runs."""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ReproManifest:
    """Snapshot of software versions and deterministic runtime parameters."""

    captured_at_utc: str
    python_version: str
    platform_system: str
    torch_version: str
    numpy_version: str
    cuda_available: bool
    cudnn_deterministic: bool
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_repro_manifest(seed: int = 42) -> ReproManifest:
    """Collect current runtime reproducibility metadata."""
    det = bool(getattr(getattr(torch, "backends", None), "cudnn", None) and torch.backends.cudnn.deterministic)
    return ReproManifest(
        captured_at_utc=datetime.now(UTC).isoformat(),
        python_version=platform.python_version(),
        platform_system=platform.system(),
        torch_version=torch.__version__,
        numpy_version=np.__version__,
        cuda_available=bool(torch.cuda.is_available()),
        cudnn_deterministic=det,
        seed=int(seed),
    )


def format_manifest_markdown(manifest: ReproManifest) -> str:
    """Render a compact Markdown environment table for research logs."""
    lines = [
        "| Parameter | Value |",
        "|---|---|",
        f"| Timestamp (UTC) | `{manifest.captured_at_utc}` |",
        f"| Python | `{manifest.python_version}` ({manifest.platform_system}) |",
        f"| PyTorch | `{manifest.torch_version}` (CUDA: `{manifest.cuda_available}`) |",
        f"| NumPy | `{manifest.numpy_version}` |",
        f"| Seed | `{manifest.seed}` (cuDNN deterministic: `{manifest.cudnn_deterministic}`) |",
    ]
    return "\n".join(lines)
