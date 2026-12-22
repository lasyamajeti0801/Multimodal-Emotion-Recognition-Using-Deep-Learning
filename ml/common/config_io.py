"""Serialization and runtime validation helpers for MLConfig."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ml.common.config import MLConfig, get_ml_config


def ml_config_to_dict(cfg: MLConfig | None = None) -> dict[str, Any]:
    """Convert ``MLConfig`` into a JSON-serializable dictionary."""
    target = cfg or get_ml_config()
    raw = asdict(target)
    raw["project_root"] = str(target.project_root)
    return raw


def validate_ml_config(cfg: MLConfig) -> list[str]:
    """Validate structural bounds for image, speech, text, and fusion hyperparameters."""
    errors: list[str] = []
    if cfg.face_image_size < 16:
        errors.append("face_image_size must be >= 16")
    if cfg.face_channels not in (1, 3):
        errors.append("face_channels must be 1 or 3")
    if cfg.sample_rate <= 0 or cfg.audio_duration_sec <= 0:
        errors.append("sample_rate and audio_duration_sec must be positive")
    if cfg.n_mfcc <= 0 or cfg.n_mels <= 0:
        errors.append("n_mfcc and n_mels must be positive")
    if cfg.text_max_length <= 0 or cfg.text_vocab_size < 10:
        errors.append("text_max_length must be > 0 and text_vocab_size >= 10")
    if cfg.embedding_dim <= 0 or not (0.0 <= cfg.fusion_dropout < 1.0):
        errors.append("embedding_dim must be > 0 and fusion_dropout in [0, 1)")
    return errors


def save_ml_config_json(output_path: Path, cfg: MLConfig | None = None) -> Path:
    """Validate and persist MLConfig as formatted JSON."""
    target = cfg or get_ml_config()
    errors = validate_ml_config(target)
    if errors:
        raise ValueError("Invalid MLConfig: " + "; ".join(errors))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(ml_config_to_dict(target), indent=2), encoding="utf-8")
    return output_path
