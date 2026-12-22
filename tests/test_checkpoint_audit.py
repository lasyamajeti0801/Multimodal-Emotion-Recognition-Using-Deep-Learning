"""Unit tests for checkpoint SHA-256 and loadability auditing."""

from __future__ import annotations

from pathlib import Path

import torch

from ml.common.checkpoint_audit import (
    audit_checkpoint_directory,
    audit_checkpoint_file,
    compute_file_sha256,
)


def test_audit_valid_and_corrupt_checkpoints(tmp_path: Path) -> None:
    good = tmp_path / "good.pt"
    torch.save({"model_state_dict": {}, "epoch": 5}, good)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not-a-valid-pt-file")

    entries = audit_checkpoint_directory(tmp_path)
    assert [e.filename for e in entries] == ["corrupt.pt", "good.pt"]
    assert entries[0].loadable is False
    assert entries[1].loadable is True
    assert entries[1].top_level_keys == ["epoch", "model_state_dict"]
    assert len(compute_file_sha256(good)) == 64
    assert audit_checkpoint_file(good).size_bytes > 0
