"""Spatial summary statistics for Grad-CAM attribution maps."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GradCAMStats:
    """Quantitative saliency dispersion metrics over a normalized 2D heatmap."""

    peak_y: int
    peak_x: int
    peak_intensity: float
    center_energy_ratio: float
    spatial_entropy: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_gradcam_heatmap(heatmap: np.ndarray) -> GradCAMStats:
    """Compute peak location, central ROI focus ratio, and normalized spatial entropy."""
    if heatmap.ndim != 2 or heatmap.size == 0:
        raise ValueError("Expected a non-empty 2D Grad-CAM heatmap.")

    arr = np.clip(heatmap.astype(np.float64), 0.0, None)
    h, w = arr.shape
    max_val = float(np.max(arr))
    flat_idx = int(np.argmax(arr))
    peak_y, peak_x = divmod(flat_idx, w)

    total_mass = float(np.sum(arr))
    if total_mass <= 1e-12:
        return GradCAMStats(
            peak_y=peak_y,
            peak_x=peak_x,
            peak_intensity=0.0,
            center_energy_ratio=0.0,
            spatial_entropy=0.0,
        )

    y0, y1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
    x0, x1 = w // 4, max(w // 4 + 1, (3 * w) // 4)
    center_ratio = float(np.sum(arr[y0:y1, x0:x1]) / total_mass)

    probs = (arr / total_mass).ravel()
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    norm_entropy = entropy / math.log2(arr.size) if arr.size > 1 else 0.0

    return GradCAMStats(
        peak_y=peak_y,
        peak_x=peak_x,
        peak_intensity=round(max_val, 4),
        center_energy_ratio=round(center_ratio, 4),
        spatial_entropy=round(norm_entropy, 4),
    )
