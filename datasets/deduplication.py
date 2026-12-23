"""Dataset deduplication utilities to prevent near-duplicate train/test leakage."""

from __future__ import annotations

import hashlib
from pathlib import Path

from datasets.loaders import DataSample
from ml.text.preprocessor import clean_text


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def deduplicate_samples(
    samples: list[DataSample],
    hash_media_files: bool = True,
) -> tuple[list[DataSample], int]:
    """Remove duplicate text utterances and identical media files while preserving order.

    Returns ``(unique_samples, removed_count)``.
    """
    seen_keys: set[str] = set()
    unique: list[DataSample] = []
    removed = 0

    for sample in samples:
        fp_parts: list[str] = []
        if sample.text is not None:
            fp_parts.append(f"txt:{clean_text(sample.text)}")
        if sample.image_path:
            p = Path(sample.image_path)
            if hash_media_files and p.exists():
                fp_parts.append(f"img:{_file_sha256(p)}")
            else:
                fp_parts.append(f"img_path:{sample.image_path}")
        if sample.audio_path:
            p = Path(sample.audio_path)
            if hash_media_files and p.exists():
                fp_parts.append(f"aud:{_file_sha256(p)}")
            else:
                fp_parts.append(f"aud_path:{sample.audio_path}")

        fingerprint = "|".join(fp_parts) if fp_parts else f"id:{sample.sample_id}"
        if fingerprint in seen_keys:
            removed += 1
            continue
        seen_keys.add(fingerprint)
        unique.append(sample)

    return unique, removed
