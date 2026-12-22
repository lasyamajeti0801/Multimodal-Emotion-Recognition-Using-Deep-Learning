"""Deterministic data augmentation utilities for image, speech, and text modalities."""

from __future__ import annotations

import cv2
import numpy as np


def augment_face_image(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic facial expression augmentations (flip, brightness/contrast, small rotation)."""
    out = image.copy()
    if rng.random() < 0.5:
        out = np.fliplr(out)

    alpha = float(rng.uniform(0.88, 1.12))
    beta = float(rng.uniform(-12.0, 12.0))
    out = np.clip(out.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(image.dtype)

    angle = float(rng.uniform(-8.0, 8.0))
    h, w = out.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return out


def augment_audio_waveform(waveform: np.ndarray, rng: np.random.Generator, sample_rate: int = 16000) -> np.ndarray:
    """Apply speech augmentations: gain jitter, circular shift, and additive low-level noise."""
    out = waveform.astype(np.float32).copy()
    gain = float(rng.uniform(0.85, 1.15))
    out *= gain

    max_shift = int(0.08 * sample_rate)
    if len(out) > max_shift > 0:
        shift = int(rng.integers(-max_shift, max_shift))
        out = np.roll(out, shift)

    noise_std = float(rng.uniform(0.0, 0.008))
    if noise_std > 0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)

    return np.clip(out, -1.0, 1.0)


def augment_text_tokens(text: str, rng: np.random.Generator, drop_prob: float = 0.1) -> str:
    """Apply light random word dropout while keeping at least 2 tokens."""
    tokens = text.split()
    if len(tokens) <= 3:
        return text
    kept = [tok for tok in tokens if rng.random() > drop_prob]
    if len(kept) < 2:
        return text
    return " ".join(kept)
