"""Central ML configuration for paths, preprocessing, and model hyperparameters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MLConfig:
    """Immutable configuration object shared across ML training and inference."""

    project_root: Path = field(default_factory=_project_root)
    seed: int = 42
    device: str = field(default_factory=lambda: os.getenv("MER_DEVICE", "cpu"))

    # Facial pipeline parameters
    face_image_size: int = 48
    face_channels: int = 1

    # Speech pipeline parameters
    sample_rate: int = 16000
    audio_duration_sec: float = 3.0
    n_mfcc: int = 40
    n_mels: int = 64
    hop_length: int = 512
    n_fft: int = 1024

    # Text pipeline parameters
    text_max_length: int = 96
    text_vocab_size: int = 8000
    hf_text_model: str = field(
        default_factory=lambda: os.getenv(
            "MER_HF_TEXT_MODEL", "j-hartmann/emotion-english-distilroberta-base"
        )
    )
    enable_hf_download: bool = field(
        default_factory=lambda: os.getenv("MER_ENABLE_HF_DOWNLOAD", "false").lower() == "true"
    )

    # Multimodal fusion parameters
    embedding_dim: int = 128
    fusion_dropout: float = 0.2

    @property
    def checkpoints_dir(self) -> Path:
        return self.project_root / "ml" / "checkpoints"

    @property
    def datasets_raw_dir(self) -> Path:
        return self.project_root / "datasets" / "raw"

    @property
    def datasets_processed_dir(self) -> Path:
        return self.project_root / "datasets" / "processed"

    @property
    def experiments_results_dir(self) -> Path:
        return self.project_root / "experiments" / "results"


@lru_cache(maxsize=1)
def get_ml_config() -> MLConfig:
    """Return cached singleton MLConfig instance."""
    return MLConfig()
