"""Unit tests for facial image quality assessment."""

from __future__ import annotations

import numpy as np
import pytest

from ml.facial.quality import assess_face_quality


def test_sharp_well_lit_face_passes_quality_check() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(50, 210, size=(48, 48), dtype=np.uint8)
    metrics = assess_face_quality(img)
    assert metrics.is_acceptable is True
    assert metrics.warnings == []


def test_flat_dark_image_flags_exposure_and_blur() -> None:
    flat = np.full((48, 48), 5, dtype=np.uint8)
    metrics = assess_face_quality(flat)
    assert metrics.is_acceptable is False
    assert len(metrics.warnings) >= 2


def test_empty_face_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        assess_face_quality(np.empty((0, 0), dtype=np.uint8))
