"""Deterministic seeding utilities for reproducible ML experiments."""

from __future__ import annotations

import os
import random
import sys

import numpy as np


def set_global_seed(seed: int = 42, include_tensorflow: bool = False) -> None:
    """Seed Python, NumPy, and deep learning backends deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if "torch" in sys.modules:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    if include_tensorflow or "tensorflow" in sys.modules:
        try:
            import tensorflow as tf

            tf.random.set_seed(seed)
        except ImportError:
            pass
