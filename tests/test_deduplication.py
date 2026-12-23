"""Unit tests for dataset deduplication preventing duplicate sample leakage."""

from __future__ import annotations

from pathlib import Path

from datasets.deduplication import deduplicate_samples
from datasets.loaders import DataSample


def test_deduplicate_text_normalization() -> None:
    samples = [
        DataSample("s1", "goemotions", "happy", 3, "g1", text="I'm SO happy!"),
        DataSample("s2", "goemotions", "happy", 3, "g2", text="i am so happy!"),
        DataSample("s3", "goemotions", "sad", 5, "g3", text="I feel very sad today"),
    ]
    unique, removed = deduplicate_samples(samples, hash_media_files=False)
    assert removed == 1
    assert [s.sample_id for s in unique] == ["s1", "s3"]


def test_deduplicate_identical_media_bytes(tmp_path: Path) -> None:
    f1 = tmp_path / "a.png"
    f2 = tmp_path / "b.png"
    f3 = tmp_path / "c.png"
    f1.write_bytes(b"same-image-bytes")
    f2.write_bytes(b"same-image-bytes")
    f3.write_bytes(b"different-image-bytes")

    samples = [
        DataSample("i1", "fer2013", "happy", 3, "g1", image_path=str(f1)),
        DataSample("i2", "fer2013", "happy", 3, "g2", image_path=str(f2)),
        DataSample("i3", "fer2013", "sad", 5, "g3", image_path=str(f3)),
    ]
    unique, removed = deduplicate_samples(samples, hash_media_files=True)
    assert removed == 1
    assert [s.sample_id for s in unique] == ["i1", "i3"]
