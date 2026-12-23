"""Facial Action-Region & Landmark Geometry Extraction (OpenCV + optional MediaPipe)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class FacialGeometryMetrics:
    """Interpretable facial region descriptors extracted from a 48x48 or larger ROI."""

    eyes_detected: int
    smile_detected: bool
    brow_contrast: float
    mouth_openness_proxy: float
    upper_lower_energy_ratio: float
    facial_symmetry_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
_SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")


def extract_facial_geometry(gray_roi: np.ndarray) -> FacialGeometryMetrics:
    """Extract interpretable eye, brow, mouth, and symmetry descriptors from a grayscale face ROI."""
    if gray_roi.ndim == 3:
        gray = cv2.cvtColor(gray_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_roi

    if gray.size == 0:
        raise ValueError("Input facial ROI is empty.")

    resized = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_CUBIC)

    eyes_count = 0
    if not _EYE_CASCADE.empty():
        upper = resized[:56, :]
        eyes = _EYE_CASCADE.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10))
        eyes_count = int(len(eyes))

    smile_found = False
    if not _SMILE_CASCADE.empty():
        lower = resized[48:, :]
        smiles = _SMILE_CASCADE.detectMultiScale(lower, scaleFactor=1.2, minNeighbors=8, minSize=(16, 10))
        smile_found = len(smiles) > 0

    # Brow / upper-eye horizontal edge strength
    sobel_y = cv2.Sobel(resized.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    brow_band = np.abs(sobel_y[18:36, 16:80])
    brow_contrast = float(np.mean(brow_band) / 255.0)

    # Mouth region vertical edge energy & darkness variance proxy for mouth opening
    mouth_patch = resized[60:86, 26:70].astype(np.float32)
    mouth_openness = float(np.std(mouth_patch) / 128.0)

    upper_energy = float(np.mean(np.abs(sobel_y[:48, :]))) + 1e-6
    lower_energy = float(np.mean(np.abs(sobel_y[48:, :]))) + 1e-6
    ratio = upper_energy / lower_energy

    # Left-right facial symmetry via normalized cross-similarity
    left = resized[:, :48].astype(np.float32)
    right_flipped = np.fliplr(resized[:, 48:]).astype(np.float32)
    mae = float(np.mean(np.abs(left - right_flipped)) / 255.0)
    symmetry = max(0.0, min(1.0, 1.0 - mae * 2.0))

    return FacialGeometryMetrics(
        eyes_detected=eyes_count,
        smile_detected=smile_found,
        brow_contrast=round(brow_contrast, 4),
        mouth_openness_proxy=round(mouth_openness, 4),
        upper_lower_energy_ratio=round(ratio, 4),
        facial_symmetry_score=round(symmetry, 4),
    )
