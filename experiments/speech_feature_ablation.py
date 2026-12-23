"""Speech representation ablation helper comparing MFCC-only vs MFCC+Mel vs Full 115-ch features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.common.config import get_ml_config


@dataclass(frozen=True)
class SpeechFeatureSliceSpec:
    name: str
    start_idx: int
    end_idx: int


def get_speech_feature_slices() -> list[SpeechFeatureSliceSpec]:
    """Return channel slice boundaries for controlled speech ablation studies."""
    cfg = get_ml_config()
    n_mfcc = cfg.n_mfcc  # 40
    n_mels = cfg.n_mels  # 64
    return [
        SpeechFeatureSliceSpec("mfcc_only", 0, n_mfcc),
        SpeechFeatureSliceSpec("mfcc_plus_mel", 0, n_mfcc + n_mels),
        SpeechFeatureSliceSpec("full_115ch_prosody_spectral", 0, n_mfcc + n_mels + 11),
    ]


def slice_acoustic_features(feature_matrix: np.ndarray, spec_name: str) -> np.ndarray:
    """Slice ``(N, 115, T)`` or ``(115, T)`` acoustic tensors to the requested representation."""
    specs = {s.name: s for s in get_speech_feature_slices()}
    if spec_name not in specs:
        raise ValueError(f"Unknown speech feature spec '{spec_name}'. Available: {list(specs)}")
    spec = specs[spec_name]
    if feature_matrix.ndim == 2:
        return feature_matrix[spec.start_idx : spec.end_idx, :]
    if feature_matrix.ndim == 3:
        return feature_matrix[:, spec.start_idx : spec.end_idx, :]
    raise ValueError("feature_matrix must be 2D (F, T) or 3D (N, F, T).")
