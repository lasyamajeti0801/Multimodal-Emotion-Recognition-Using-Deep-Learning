"""Unit tests for acoustic feature group saliency ranking."""

from __future__ import annotations

import numpy as np
import pytest

from ml.speech.saliency import compute_acoustic_group_energy, rank_acoustic_cues


def test_group_energy_sums_near_one_and_ranks_dominant_band() -> None:
    mat = np.zeros((115, 32), dtype=np.float32)
    mat[104, :] = 5.0  # pitch_f0 band
    mat[0:40, :] = 0.5
    scores = compute_acoustic_group_energy(mat)
    assert abs(sum(scores.values()) - 1.0) < 0.01
    ranked = rank_acoustic_cues(scores)
    assert ranked[0]["group"] == "pitch_f0"


def test_invalid_feature_matrix_shape_raises() -> None:
    with pytest.raises(ValueError, match="115"):
        compute_acoustic_group_energy(np.zeros((40, 10), dtype=np.float32))
