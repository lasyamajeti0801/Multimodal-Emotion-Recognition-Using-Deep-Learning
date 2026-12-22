"""Unit tests for dataset manifest generation and checksum verification."""

from __future__ import annotations

from pathlib import Path

from datasets.loaders import DataSample
from datasets.manifest import save_manifest_json, verify_manifest_integrity


def test_manifest_detects_clean_and_modified_files(tmp_path: Path) -> None:
    img = tmp_path / "face.png"
    img.write_bytes(b"fake-png-content-1")
    sample = DataSample(
        sample_id="s-01",
        group_id="actor-01",
        emotion="happy",
        label_idx=3,
        dataset="fer2013",
        image_path=str(img),
        text="great result",
    )
    manifest_file = save_manifest_json([sample], tmp_path / "manifest.json")
    ok = verify_manifest_integrity(manifest_file)
    assert ok == {"verified": 1, "mismatched": 0, "missing": 0}

    img.write_bytes(b"tampered-content")
    bad = verify_manifest_integrity(manifest_file)
    assert bad["mismatched"] == 1
