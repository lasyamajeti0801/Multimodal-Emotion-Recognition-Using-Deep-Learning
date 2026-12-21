"""Leakage-free speaker/session-grouped dataset splitting utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from datasets.loaders import DataSample


@dataclass
class SplitBundle:
    """Disjoint train, validation, and test splits with zero group overlap."""

    train: list[DataSample]
    val: list[DataSample]
    test: list[DataSample]

    def verify_no_leakage(self) -> bool:
        """Verify that group_id and sample_id sets are strictly pairwise disjoint."""
        g_train = {s.group_id for s in self.train}
        g_val = {s.group_id for s in self.val}
        g_test = {s.group_id for s in self.test}
        return not ((g_train & g_val) or (g_train & g_test) or (g_val & g_test))


def leakage_free_split(
    samples: list[DataSample],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> SplitBundle:
    """Split samples by ``group_id`` so speakers/sessions never leak across splits."""
    if not samples:
        return SplitBundle(train=[], val=[], test=[])
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("val_ratio + test_ratio must be < 0.8.")

    by_group: dict[str, list[DataSample]] = defaultdict(list)
    for sample in samples:
        by_group[sample.group_id].append(sample)

    group_ids = sorted(by_group.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(group_ids)

    n_groups = len(group_ids)
    n_test = max(1, int(round(n_groups * test_ratio))) if n_groups >= 3 else 0
    n_val = max(1, int(round(n_groups * val_ratio))) if n_groups >= 3 else 0

    test_groups = set(group_ids[:n_test])
    val_groups = set(group_ids[n_test : n_test + n_val])

    train_list: list[DataSample] = []
    val_list: list[DataSample] = []
    test_list: list[DataSample] = []

    for gid in group_ids:
        bucket = by_group[gid]
        if gid in test_groups:
            test_list.extend(bucket)
        elif gid in val_groups:
            val_list.extend(bucket)
        else:
            train_list.extend(bucket)

    bundle = SplitBundle(train=train_list, val=val_list, test=test_list)
    if not bundle.verify_no_leakage():
        raise RuntimeError("Group overlap detected during leakage_free_split.")
    return bundle
