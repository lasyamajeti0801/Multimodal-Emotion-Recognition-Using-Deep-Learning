"""Calibration convergence and fallback tests for fit_temperature_scaling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.training.calibration import fit_temperature_scaling


def test_small_validation_set_returns_identity_temperature() -> None:
    logits = np.zeros((5, 7), dtype=np.float32)
    labels = np.zeros(5, dtype=np.int64)
    assert fit_temperature_scaling(logits, labels) == 1.0


def test_temperature_scaling_improves_overconfident_nll() -> None:
    rng = np.random.default_rng(12)
    n = 120
    labels = rng.integers(0, 7, size=n, dtype=np.int64)
    logits = rng.normal(0.0, 2.5, size=(n, 7)).astype(np.float32)
    for i in range(n):
        if i % 4 != 0:
            logits[i, labels[i]] += 6.0  # artificially overconfident scale

    temp = fit_temperature_scaling(logits, labels)
    assert 0.25 <= temp <= 5.0

    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.long)
    nll_before = float(F.cross_entropy(lt, yt).item())
    nll_after = float(F.cross_entropy(lt / temp, yt).item())
    assert nll_after <= nll_before + 1e-4
