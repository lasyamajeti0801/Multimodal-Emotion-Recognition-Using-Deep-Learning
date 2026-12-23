"""Unit tests for batched facial inference helper."""

from __future__ import annotations

import numpy as np

from ml.facial.batch import predict_facial_batch
from ml.facial.model import FacialSEResNet


def test_predict_facial_batch_shapes_and_empty() -> None:
    model = FacialSEResNet()
    probs_empty, emb_empty = predict_facial_batch(model, [])
    assert probs_empty.shape == (0, 7)
    assert emb_empty.shape == (0, 128)

    imgs = [np.full((64, 64, 3), 100 + i * 10, dtype=np.uint8) for i in range(5)]
    probs, emb = predict_facial_batch(model, imgs, batch_size=2)
    assert probs.shape == (5, 7)
    assert emb.shape == (5, 128)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), atol=1e-4)
