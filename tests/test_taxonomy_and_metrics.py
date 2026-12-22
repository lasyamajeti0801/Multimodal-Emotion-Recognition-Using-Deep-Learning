"""Unit tests for canonical emotion taxonomy, seeding, and evaluation metrics."""

from __future__ import annotations

import numpy as np

from ml.common.metrics import compute_classification_metrics
from ml.common.seed import set_global_seed
from ml.common.taxonomy import EMOTION_LABELS, NUM_CLASSES, map_dataset_label


def test_canonical_labels_count_and_mapping() -> None:
    assert NUM_CLASSES == 7
    assert EMOTION_LABELS == ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    assert map_dataset_label("fer2013", 3) == "happy"
    assert map_dataset_label("ravdess", "02") == "neutral"
    assert map_dataset_label("ravdess", "08") == "surprise"
    assert map_dataset_label("cremad", "FEA") == "fear"
    assert map_dataset_label("meld", "joy") == "happy"
    assert map_dataset_label("goemotions", "gratitude") == "happy"
    assert map_dataset_label("goemotions", "remorse") == "sad"
    assert map_dataset_label("unknown_ds", "nonexistent") is None


def test_metrics_computation_exact_values() -> None:
    y_true = np.array([0, 1, 2, 3, 4, 5, 6, 0, 3, 4])
    y_prob = np.full((10, 7), 0.02, dtype=np.float64)
    for i, lbl in enumerate(y_true):
        y_prob[i, lbl] = 0.88

    report = compute_classification_metrics(y_true, y_prob)
    assert report.accuracy == 1.0
    assert report.macro_f1 == 1.0
    assert report.roc_auc_macro == 1.0
    assert report.support_total == 10
    assert 0.0 <= report.ece <= 0.2
    assert len(report.confusion_matrix) == 7


def test_seed_reproducibility() -> None:
    set_global_seed(123)
    a = np.random.rand(5)
    set_global_seed(123)
    b = np.random.rand(5)
    np.testing.assert_allclose(a, b)
