"""Facial image quality diagnostics (blur, contrast, exposure clipping)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceQualityMetrics:
    """Signal-quality summary for a cropped grayscale face ROI."""

    blur_laplacian_var: float
    mean_luminance: float
    contrast_std: float
    clipped_dark_ratio: float
    clipped_bright_ratio: float
    is_acceptable: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_face_quality(
    image: np.ndarray,
    min_laplacian_var: float = 15.0,
    min_contrast_std: float = 12.0,
) -> FaceQualityMetrics:
    """Compute blur, illumination, and clipping metrics on a face crop."""
    if image.size == 0:
        raise ValueError("Input face crop is empty.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_lum = float(np.mean(gray_f))
    contrast = float(np.std(gray_f))
    dark_ratio = float(np.mean(gray <= 8))
    bright_ratio = float(np.mean(gray >= 247))

    warnings: list[str] = []
    if lap_var < min_laplacian_var:
        warnings.append("Low spatial sharpness / possible motion blur.")
    if contrast < min_contrast_std:
        warnings.append("Low dynamic contrast; expression features may be weak.")
    if mean_lum < 40.0 or dark_ratio > 0.35:
        warnings.append("Underexposed facial region.")
    if mean_lum > 220.0 or bright_ratio > 0.35:
        warnings.append("Overexposed facial region.")

    return FaceQualityMetrics(
        blur_laplacian_var=round(lap_var, 3),
        mean_luminance=round(mean_lum, 2),
        contrast_std=round(contrast, 2),
        clipped_dark_ratio=round(dark_ratio, 4),
        clipped_bright_ratio=round(bright_ratio, 4),
        is_acceptable=len(warnings) == 0,
        warnings=warnings,
    )
