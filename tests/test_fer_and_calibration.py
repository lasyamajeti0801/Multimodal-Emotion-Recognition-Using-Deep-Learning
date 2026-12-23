"""Unit tests for FER-2013 loader, split edge cases, and temperature scaling calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from datasets.loaders import DataSample, load_fer2013_directory_samples
from datasets.splits import leakage_free_split
from ml.training import fit_temperature_scaling


def test_fer2013_directory_loader(tmp_path: Path) -> None:
    (tmp_path / "train" / "happy").mkdir(parents=True)
    (tmp_path / "test" / "angry").mkdir(parents=True)
    (tmp_path / "train" / "happy" / "img1.png").write_bytes(b"png1")
    (tmp_path / "test" / "angry" / "img2.jpg").write_bytes(b"jpg2")

    samples = load_fer2013_directory_samples(tmp_path)
    assert len(samples) == 2
    by_id = {s.sample_id: s for s in samples}
    assert by_id["fer2013_img1"].emotion == "happy"
    assert by_id["fer2013_img1"].split_hint == "train"
    assert by_id["fer2013_img2"].emotion == "angry"
    assert by_id["fer2013_img2"].split_hint == "test"


def test_leakage_free_split_edge_cases() -> None:
    empty = leakage_free_split([])
    assert empty.train == [] and empty.val == [] and empty.test == []

    tiny = [DataSample("s1", "fer2013", "happy", 3, "g1")]
    tiny_bundle = leakage_free_split(tiny)
    assert len(tiny_bundle.train) == 1

    with pytest.raises(ValueError):
        leakage_free_split(tiny, val_ratio=0.5, test_ratio=0.4)


def test_temperature_scaling_bounds_and_short_fallback() -> None:
    assert fit_temperature_scaling(np.zeros((5, 7)), np.zeros(5, dtype=np.int64)) == 1.0

    rng = np.random.default_rng(11)
    y = rng.integers(0, 7, size=60)
    logits = rng.normal(0, 0.5, size=(60, 7)).astype(np.float32)
    for i, lbl in enumerate(y):
        logits[i, lbl] += 4.5  # intentionally overconfident
    temp = fit_temperature_scaling(logits, y)
    assert 0.25 <= temp <= 5.0
