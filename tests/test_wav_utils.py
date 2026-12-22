"""Unit tests for lightweight RIFF WAV header inspection."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from ml.speech.wav_utils import inspect_wav_bytes


def _make_wav_bytes(sr: int = 16000, n_samples: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.zeros(n_samples, dtype=np.int16).tobytes())
    return buf.getvalue()


def test_inspect_valid_wav_bytes() -> None:
    info = inspect_wav_bytes(_make_wav_bytes(16000, 8000))
    assert info.channels == 1
    assert info.sample_rate_hz == 16000
    assert info.duration_sec == 0.5


def test_inspect_invalid_wav_bytes_raises() -> None:
    with pytest.raises(ValueError, match="Invalid WAV header"):
        inspect_wav_bytes(b"not-a-wav")
