"""Speech signal quality diagnostics (SNR estimate, clipping, silence ratio)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpeechQualityReport:
    """Acoustic signal integrity metrics prior to SER feature extraction."""

    rms_energy: float
    peak_amplitude: float
    clipping_ratio: float
    silence_ratio: float
    estimated_snr_db: float
    is_acceptable: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_speech_quality(
    waveform: np.ndarray,
    frame_size: int = 400,
    silence_threshold: float = 0.015,
) -> SpeechQualityReport:
    """Estimate signal-to-noise proxy, clipping, and silence over a 1D mono waveform."""
    y = np.asarray(waveform, dtype=np.float32).ravel()
    if y.size == 0:
        raise ValueError("Input waveform is empty.")

    abs_y = np.abs(y)
    rms = float(np.sqrt(np.mean(y**2)))
    peak = float(np.max(abs_y))
    clipping_ratio = float(np.mean(abs_y >= 0.995))

    n_frames = max(1, len(y) // frame_size)
    usable = y[: n_frames * frame_size]
    if len(usable) >= frame_size:
        frames = usable.reshape(n_frames, frame_size)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    else:
        frame_rms = np.array([rms], dtype=np.float32)

    silence_ratio = float(np.mean(frame_rms < silence_threshold))
    noise_floor = float(np.percentile(frame_rms, 15)) + 1e-6
    signal_top = float(np.percentile(frame_rms, 90)) + 1e-6
    snr_db = float(20.0 * np.log10(signal_top / noise_floor))

    warnings: list[str] = []
    if rms < 0.005:
        warnings.append("Very low speech amplitude / near-silent recording.")
    if clipping_ratio > 0.02:
        warnings.append("Audio clipping detected; gain may distort spectral features.")
    if silence_ratio > 0.85:
        warnings.append("Over 85% of frames are silent.")

    return SpeechQualityReport(
        rms_energy=round(rms, 5),
        peak_amplitude=round(peak, 5),
        clipping_ratio=round(clipping_ratio, 5),
        silence_ratio=round(silence_ratio, 4),
        estimated_snr_db=round(snr_db, 2),
        is_acceptable=len(warnings) == 0,
        warnings=warnings,
    )
