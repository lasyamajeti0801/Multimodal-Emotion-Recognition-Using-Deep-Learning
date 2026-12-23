"""Edge-case tests for DecisionLevelFusion and stochastic Modality-Dropout masking."""

from __future__ import annotations

import numpy as np
import pytest

from ml.common.taxonomy import EMOTION_LABELS
from ml.fusion.models import DecisionLevelFusion
from ml.training.train_fusion import _sample_modality_dropout_masks


def test_decision_fusion_uniform_vs_entropy_and_empty_error() -> None:
    dec = DecisionLevelFusion(prior_weights=(0.4, 0.3, 0.3))
    confident_happy = np.array([0.01, 0.01, 0.01, 0.94, 0.01, 0.01, 0.01])
    uncertain_sad = np.array([0.14, 0.14, 0.14, 0.14, 0.14, 0.16, 0.14])

    fused_ent, w_ent = dec.fuse([confident_happy, uncertain_sad, None], entropy_weighting=True)
    fused_uni, w_uni = dec.fuse([confident_happy, uncertain_sad, None], entropy_weighting=False)

    assert w_ent[2] == 0.0 and w_uni[2] == 0.0
    assert w_ent[0] > w_uni[0]  # entropy weighting boosts confident modality
    assert EMOTION_LABELS[int(np.argmax(fused_ent))] == "happy"
    assert abs(float(np.sum(fused_uni)) - 1.0) < 1e-6

    with pytest.raises(ValueError):
        dec.fuse([None, None, None])


def test_modality_dropout_always_keeps_at_least_one_modality() -> None:
    rng = np.random.default_rng(99)
    masks = _sample_modality_dropout_masks(batch_size=128, rng=rng)
    assert masks.shape == (128, 3)
    assert np.all(masks.sum(axis=1) >= 1.0)
    assert set(np.unique(masks)).issubset({0.0, 1.0})
