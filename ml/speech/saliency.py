"""Acoustic group saliency normalization and cue ranking."""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_GROUPS: dict[str, slice] = {
    "mfcc": slice(0, 40),
    "mel_spectrogram": slice(40, 104),
    "pitch_f0": slice(104, 105),
    "energy_rhythm": slice(105, 107),
    "spectral_shape": slice(107, 115),
}


def compute_acoustic_group_energy(feature_matrix: np.ndarray) -> dict[str, float]:
    """Compute normalized relative L1 activation shares across acoustic feature groups."""
    mat = np.asarray(feature_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 115:
        raise ValueError("Expected feature_matrix shape (115, T).")

    raw_scores = {
        name: float(np.mean(np.abs(mat[slc, :])))
        for name, slc in FEATURE_GROUPS.items()
    }
    total = float(sum(raw_scores.values()))
    if total <= 1e-12:
        uniform = round(1.0 / len(FEATURE_GROUPS), 4)
        return {k: uniform for k in FEATURE_GROUPS}
    return {k: round(v / total, 4) for k, v in raw_scores.items()}


def rank_acoustic_cues(group_scores: dict[str, float]) -> list[dict[str, Any]]:
    """Return sorted feature group contributions descending by importance."""
    ordered = sorted(group_scores.items(), key=lambda kv: (-float(kv[1]), kv[0]))
    return [{"group": name, "importance": round(float(score), 4)} for name, score in ordered]
