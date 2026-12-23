"""Lightweight RIFF WAV metadata inspection utility."""

from __future__ import annotations

import io
import wave
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class WavHeaderInfo:
    """Metadata parsed directly from RIFF WAV header bytes."""

    channels: int
    sample_width_bytes: int
    sample_rate_hz: int
    n_frames: int
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_wav_bytes(wav_bytes: bytes) -> WavHeaderInfo:
    """Parse sample rate, channel count, and duration from a WAV payload."""
    if not wav_bytes:
        raise ValueError("WAV payload is empty.")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.getnframes()
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV header: {exc}") from exc

    dur = (frames / float(sr)) if sr > 0 else 0.0
    return WavHeaderInfo(
        channels=ch,
        sample_width_bytes=sw,
        sample_rate_hz=sr,
        n_frames=frames,
        duration_sec=round(dur, 4),
    )
