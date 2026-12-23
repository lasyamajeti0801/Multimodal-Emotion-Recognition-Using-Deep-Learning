"""Prosodic F0 pitch contour summary descriptors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ProsodySummary:
    """Summary of voiced fundamental frequency (F0) dynamics."""

    voiced_frames: int
    total_frames: int
    voiced_ratio: float
    f0_mean_hz: float
    f0_std_hz: float
    f0_iqr_hz: float
    pitch_jitter: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_pitch_contour(f0_hz: np.ndarray, fmin: float = 65.0, fmax: float = 450.0) -> ProsodySummary:
    """Summarize valid voiced frames inside ``[fmin, fmax]`` Hz."""
    arr = np.asarray(f0_hz, dtype=np.float64).ravel()
    total = int(arr.size)
    if total == 0:
        raise ValueError("Pitch contour array cannot be empty.")

    voiced_mask = np.isfinite(arr) & (arr >= fmin) & (arr <= fmax)
    voiced = arr[voiced_mask]
    n_voiced = int(voiced.size)
    if n_voiced == 0:
        return ProsodySummary(
            voiced_frames=0,
            total_frames=total,
            voiced_ratio=0.0,
            f0_mean_hz=0.0,
            f0_std_hz=0.0,
            f0_iqr_hz=0.0,
            pitch_jitter=0.0,
        )

    mean_f0 = float(np.mean(voiced))
    std_f0 = float(np.std(voiced))
    q75, q25 = np.percentile(voiced, [75, 25])
    iqr_f0 = float(q75 - q25)
    jitter = float(np.mean(np.abs(np.diff(voiced))) / max(mean_f0, 1e-6)) if n_voiced >= 2 else 0.0

    return ProsodySummary(
        voiced_frames=n_voiced,
        total_frames=total,
        voiced_ratio=round(n_voiced / total, 4),
        f0_mean_hz=round(mean_f0, 2),
        f0_std_hz=round(std_f0, 2),
        f0_iqr_hz=round(iqr_f0, 2),
        pitch_jitter=round(jitter, 5),
    )
