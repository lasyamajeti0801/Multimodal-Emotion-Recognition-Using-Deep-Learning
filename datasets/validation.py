"""Dataset integrity validation and class balancing utilities."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from datasets.loaders import DataSample
from ml.common.taxonomy import EMOTION_LABELS


@dataclass
class DatasetValidationReport:
    """Summary of dataset validation checks."""

    total_samples: int
    valid_samples: int
    invalid_samples: int
    duplicate_ids: int
    class_distribution: dict[str, int]
    missing_files: int
    empty_texts: int
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_samples(samples: list[DataSample], check_files_exist: bool = True) -> DatasetValidationReport:
    """Validate sample labels, file paths, text content, and ID uniqueness."""
    seen_ids: set[str] = set()
    duplicate_ids = 0
    missing_files = 0
    empty_texts = 0
    invalid = 0
    issues: list[str] = []
    dist: Counter[str] = Counter()

    for sample in samples:
        is_ok = True
        if sample.sample_id in seen_ids:
            duplicate_ids += 1
            is_ok = False
        seen_ids.add(sample.sample_id)

        if sample.emotion not in EMOTION_LABELS:
            issues.append(f"Unknown emotion '{sample.emotion}' on {sample.sample_id}")
            is_ok = False

        if check_files_exist:
            if sample.image_path and not Path(sample.image_path).exists():
                missing_files += 1
                is_ok = False
            if sample.audio_path and not Path(sample.audio_path).exists():
                missing_files += 1
                is_ok = False

        if sample.text is not None and not sample.text.strip():
            empty_texts += 1
            is_ok = False

        if is_ok:
            dist[sample.emotion] += 1
        else:
            invalid += 1

    ordered_dist = {label: int(dist.get(label, 0)) for label in EMOTION_LABELS}
    return DatasetValidationReport(
        total_samples=len(samples),
        valid_samples=len(samples) - invalid,
        invalid_samples=invalid,
        duplicate_ids=duplicate_ids,
        class_distribution=ordered_dist,
        missing_files=missing_files,
        empty_texts=empty_texts,
        issues=issues[:25],
    )


def compute_class_weights(label_indices: list[int] | np.ndarray, num_classes: int = 7) -> np.ndarray:
    """Compute smoothed inverse-frequency class weights for imbalanced emotion datasets."""
    arr = np.asarray(label_indices, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    total = float(np.sum(counts))
    if total == 0:
        return np.ones(num_classes, dtype=np.float32)

    weights = np.zeros(num_classes, dtype=np.float64)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    if np.any(~nonzero):
        weights[~nonzero] = 1.0
    # Normalize mean weight to 1.0 for stable loss scaling
    weights /= max(float(np.mean(weights)), 1e-8)
    return weights.astype(np.float32)
