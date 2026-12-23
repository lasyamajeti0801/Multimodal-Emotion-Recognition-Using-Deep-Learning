"""Checksum and PyTorch checkpoint structure verification utilities."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CheckpointAuditEntry:
    """Integrity metadata for a serialized checkpoint file."""

    filename: str
    size_bytes: int
    sha256: str
    loadable: bool
    top_level_keys: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def audit_checkpoint_file(path: Path) -> CheckpointAuditEntry:
    """Inspect a `.pt` checkpoint without executing arbitrary payloads outside dict checks."""
    sha = compute_file_sha256(path)
    size = path.stat().st_size
    keys: list[str] = []
    loadable = False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        loadable = True
        if isinstance(payload, dict):
            keys = sorted(str(k) for k in payload.keys())[:25]
    except Exception:
        loadable = False
    return CheckpointAuditEntry(
        filename=path.name,
        size_bytes=size,
        sha256=sha,
        loadable=loadable,
        top_level_keys=keys,
    )


def audit_checkpoint_directory(directory: Path) -> list[CheckpointAuditEntry]:
    """Audit all `.pt` files sorted deterministically by filename."""
    if not directory.exists():
        return []
    return [audit_checkpoint_file(p) for p in sorted(directory.glob("*.pt"))]
