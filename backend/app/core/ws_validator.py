"""Payload validation helpers for WebSocket realtime multimodal messages."""

from __future__ import annotations

from typing import Any

ALLOWED_FUSION_STRATEGIES = frozenset({"attention", "feature", "decision"})


def validate_ws_inference_payload(
    message: dict[str, Any],
    max_b64_chars: int = 8_000_000,
) -> tuple[bool, str | None]:
    """Verify WebSocket frame message has valid strategy, size limits, and at least one modality."""
    strategy = str(message.get("strategy", "attention"))
    if strategy not in ALLOWED_FUSION_STRATEGIES:
        return False, f"Unsupported fusion strategy '{strategy}'."

    image_b64 = message.get("image_base64")
    audio_b64 = message.get("audio_base64")
    text_val = message.get("text")

    has_image = isinstance(image_b64, str) and len(image_b64.strip()) > 0
    has_audio = isinstance(audio_b64, str) and len(audio_b64.strip()) > 0
    has_text = isinstance(text_val, str) and len(text_val.strip()) > 0

    if not (has_image or has_audio or has_text):
        return False, "At least one modality (image_base64, audio_base64, or text) is required."

    if has_image and len(image_b64) > max_b64_chars:
        return False, "Encoded image frame exceeds WebSocket payload budget."
    if has_audio and len(audio_b64) > max_b64_chars:
        return False, "Encoded audio chunk exceeds WebSocket payload budget."

    return True, None
