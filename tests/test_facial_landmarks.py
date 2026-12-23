"""Unit tests for facial landmark geometry extraction and edge cases."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ml.facial.landmarks import extract_facial_geometry


def test_facial_geometry_symmetry_and_metrics() -> None:
    canvas = np.full((96, 96), 160, dtype=np.uint8)
    # Draw symmetric eyes and mouth
    cv2.circle(canvas, (30, 36), 6, 40, -1)
    cv2.circle(canvas, (66, 36), 6, 40, -1)
    cv2.ellipse(canvas, (48, 72), (14, 5), 0, 0, 180, 35, 2)

    metrics = extract_facial_geometry(canvas)
    assert metrics.facial_symmetry_score > 0.9
    assert metrics.brow_contrast >= 0.0
    assert metrics.mouth_openness_proxy > 0.0
    assert metrics.upper_lower_energy_ratio > 0.0
    as_dict = metrics.to_dict()
    assert "facial_symmetry_score" in as_dict


def test_facial_geometry_rejects_empty_roi() -> None:
    with pytest.raises(ValueError):
        extract_facial_geometry(np.zeros((0, 0), dtype=np.uint8))
