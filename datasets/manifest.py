"""Deterministic dataset manifest creation and checksum verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets.loaders import DataSample


def _sha256_text_or_file(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_sample_manifest(samples: list[DataSample]) -> list[dict[str, Any]]:
    """Build deterministic sorted manifest entries for dataset reproducibility."""
    rows: list[dict[str, Any]] = []
    for sample in sorted(samples, key=lambda s: s.sample_id):
        rows.append(
            {
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "emotion": sample.emotion,
                "dataset": sample.dataset,
                "image_sha256": _sha256_text_or_file(sample.image_path),
                "audio_sha256": _sha256_text_or_file(sample.audio_path),
                "image_path": sample.image_path,
                "audio_path": sample.audio_path,
                "has_text": bool(sample.text and sample.text.strip()),
            }
        )
    return rows


def save_manifest_json(samples: list[DataSample], output_path: Path) -> Path:
    """Persist manifest JSON cleanly to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_sample_manifest(samples)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def verify_manifest_integrity(manifest_path: Path) -> dict[str, int]:
    """Verify recorded SHA-256 digests against current files on disk."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified = 0
    mismatched = 0
    missing = 0
    for row in entries:
        for key_path, key_hash in (("image_path", "image_sha256"), ("audio_path", "audio_sha256")):
            expected = row.get(key_hash)
            file_path = row.get(key_path)
            if not expected:
                continue
            actual = _sha256_text_or_file(file_path)
            if actual is None:
                missing += 1
            elif actual != expected:
                mismatched += 1
            else:
                verified += 1
    return {"verified": verified, "mismatched": mismatched, "missing": missing}
