"""Edge-case unit tests for speech decoding, silence handling, resampling, and feature slicing."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from experiments.speech_feature_ablation import get_speech_feature_slices, slice_acoustic_features
from ml.speech.features import extract_acoustic_features, load_audio_bytes


def _wav_bytes_from_array(samples: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_silent_and_short_audio_padding() -> None:
    silent = np.zeros(4000, dtype=np.float32)  # 0.25s silent clip
    wav_bytes = _wav_bytes_from_array(silent, sr=16000)
    out = load_audio_bytes(wav_bytes, target_sr=16000, duration_sec=3.0)
    assert out.shape == (48000,)
    assert np.all(np.isfinite(out))

    feats = extract_acoustic_features(out, sample_rate=16000)
    assert feats.feature_matrix.shape[0] == 115
    assert feats.summary["mean_pitch_hz"] == 0.0


def test_resampling_and_invalid_audio_payload() -> None:
    t = np.linspace(0.0, 1.0, 8000, endpoint=False)
    tone = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    wav_8k = _wav_bytes_from_array(tone, sr=8000)
    resampled = load_audio_bytes(wav_8k, target_sr=16000, duration_sec=2.0)
    assert resampled.shape == (32000,)

    with pytest.raises(ValueError):
        load_audio_bytes(b"")
    with pytest.raises(ValueError):
        load_audio_bytes(b"not-a-valid-audio-header")


def test_speech_feature_ablation_slicing() -> None:
    specs = get_speech_feature_slices()
    assert [s.name for s in specs] == ["mfcc_only", "mfcc_plus_mel", "full_115ch_prosody_spectral"]
    dummy = np.zeros((4, 115, 94), dtype=np.float32)
    assert slice_acoustic_features(dummy, "mfcc_only").shape == (4, 40, 94)
    assert slice_acoustic_features(dummy, "mfcc_plus_mel").shape == (4, 104, 94)
    assert slice_acoustic_features(dummy, "full_115ch_prosody_spectral").shape == (4, 115, 94)
    with pytest.raises(ValueError):
        slice_acoustic_features(dummy, "invalid_spec")
