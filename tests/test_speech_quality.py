"""Unit tests for speech SNR proxy, clipping, and silence diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from ml.speech.quality import assess_speech_quality


def test_clean_sine_speech_passes_quality() -> None:
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    sig = 0.4 * np.sin(2 * np.pi * 220 * t)
    report = assess_speech_quality(sig)
    assert report.is_acceptable is True
    assert report.clipping_ratio == 0.0
    assert report.warnings == []


def test_silent_and_clipped_audio_trigger_warnings() -> None:
    silent = np.zeros(4000, dtype=np.float32)
    s_rep = assess_speech_quality(silent)
    assert s_rep.is_acceptable is False
    assert any("near-silent" in w for w in s_rep.warnings)

    clipped = np.ones(4000, dtype=np.float32)
    c_rep = assess_speech_quality(clipped)
    assert c_rep.is_acceptable is False
    assert any("clipping" in w.lower() for w in c_rep.warnings)


def test_empty_waveform_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        assess_speech_quality(np.array([], dtype=np.float32))
