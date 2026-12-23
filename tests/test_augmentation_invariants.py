"""Invariant and determinism tests for multimodal data augmentation."""

from __future__ import annotations

import numpy as np

from datasets.augmentation import (
    augment_audio_waveform,
    augment_face_image,
    augment_text_tokens,
)


def test_face_augmentation_preserves_shape_dtype_and_seed() -> None:
    img = np.full((48, 48), 120, dtype=np.uint8)
    out1 = augment_face_image(img, np.random.default_rng(7))
    out2 = augment_face_image(img, np.random.default_rng(7))
    assert out1.shape == img.shape
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)


def test_audio_augmentation_stays_bounded_in_unit_interval() -> None:
    wav = np.linspace(-0.9, 0.9, 16000, dtype=np.float32)
    out = augment_audio_waveform(wav, np.random.default_rng(11), sample_rate=16000)
    assert out.shape == wav.shape
    assert out.dtype == np.float32
    assert float(np.max(out)) <= 1.0
    assert float(np.min(out)) >= -1.0


def test_text_augmentation_keeps_short_sentences_and_minimum_tokens() -> None:
    short = "I feel happy"
    assert augment_text_tokens(short, np.random.default_rng(1), drop_prob=0.9) == short

    longer = "I am very excited about the final benchmark results today"
    out = augment_text_tokens(longer, np.random.default_rng(5), drop_prob=0.8)
    assert len(out.split()) >= 2
