"""Unit tests for prosodic F0 pitch contour analysis."""

from __future__ import annotations

import numpy as np
import pytest

from ml.speech.prosody import summarize_pitch_contour


def test_voiced_pitch_contour_metrics() -> None:
    f0 = np.array([0.0, 150.0, 160.0, 170.0, 180.0, 0.0], dtype=np.float32)
    summary = summarize_pitch_contour(f0)
    assert summary.voiced_frames == 4
    assert summary.total_frames == 6
    assert summary.f0_mean_hz == 165.0
    assert summary.f0_iqr_hz > 0.0
    assert summary.pitch_jitter > 0.0


def test_unvoiced_contour_returns_zero_stats() -> None:
    summary = summarize_pitch_contour(np.zeros(10, dtype=np.float32))
    assert summary.voiced_frames == 0
    assert summary.f0_mean_hz == 0.0


def test_empty_contour_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        summarize_pitch_contour(np.array([], dtype=np.float32))
