"""Reusable file-upload size and media-type validation guards."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".m4a"})


def validate_upload_payload(
    payload: bytes,
    filename: str | None,
    allowed_extensions: frozenset[str],
    max_bytes: int,
    kind_label: str,
) -> None:
    """Validate non-empty upload size and extension cleanly with HTTP 400/413/415 errors."""
    if not payload:
        raise HTTPException(status_code=400, detail=f"Uploaded {kind_label} payload is empty.")
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded {kind_label} exceeds maximum limit of {max_bytes} bytes.",
        )
    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in allowed_extensions:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported {kind_label} extension '{ext}'. Allowed: {sorted(allowed_extensions)}",
            )
