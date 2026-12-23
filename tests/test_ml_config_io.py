"""Unit tests for MLConfig serialization and bounds checking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.common.config import MLConfig, get_ml_config
from ml.common.config_io import ml_config_to_dict, save_ml_config_json, validate_ml_config


def test_default_config_validates_cleanly(tmp_path: Path) -> None:
    cfg = get_ml_config()
    assert validate_ml_config(cfg) == []
    payload = ml_config_to_dict(cfg)
    assert isinstance(payload["project_root"], str)

    out = save_ml_config_json(tmp_path / "cfg.json", cfg)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["embedding_dim"] == cfg.embedding_dim


def test_invalid_config_reports_all_violations(tmp_path: Path) -> None:
    bad = MLConfig(face_image_size=8, face_channels=4, fusion_dropout=1.2)
    errs = validate_ml_config(bad)
    assert len(errs) >= 3
    with pytest.raises(ValueError, match="Invalid MLConfig"):
        save_ml_config_json(tmp_path / "bad.json", bad)
