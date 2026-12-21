"""Post-hoc temperature scaling calibration on validation logits."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 minimizing validation NLL."""
    if len(val_logits) < 10:
        return 1.0

    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = torch.zeros(1, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.25, max=5.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    with torch.no_grad():
        best_temp = float(torch.exp(log_temp).clamp(min=0.25, max=5.0).item())
    return round(best_temp, 4)
