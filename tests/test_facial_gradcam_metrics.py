"""Unit tests for Grad-CAM spatial summary metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ml.facial.gradcam_metrics import summarize_gradcam_heatmap


def test_centered_hotspot_yields_high_center_ratio_and_low_entropy() -> None:
    heat = np.zeros((16, 16), dtype=np.float32)
    heat[7:9, 7:9] = 1.0
    stats = summarize_gradcam_heatmap(heat)
    assert stats.center_energy_ratio == 1.0
    assert stats.spatial_entropy < 0.35
    assert 7 <= stats.peak_x <= 8


def test_zero_heatmap_returns_zeros() -> None:
    stats = summarize_gradcam_heatmap(np.zeros((8, 8), dtype=np.float32))
    assert stats.peak_intensity == 0.0
    assert stats.center_energy_ratio == 0.0


def test_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="2D Grad-CAM"):
        summarize_gradcam_heatmap(np.ones((4, 4, 3)))
