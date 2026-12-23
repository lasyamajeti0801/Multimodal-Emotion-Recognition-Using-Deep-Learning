"""Unit tests for WebSocket realtime frame payload validation."""

from __future__ import annotations

from backend.app.core.ws_validator import validate_ws_inference_payload


def test_ws_validator_accepts_valid_multimodal_payload() -> None:
    ok, err = validate_ws_inference_payload({"text": "Feeling upbeat!", "strategy": "attention"})
    assert ok is True
    assert err is None


def test_ws_validator_rejects_empty_bad_strategy_and_oversized() -> None:
    ok_empty, _ = validate_ws_inference_payload({})
    assert ok_empty is False

    ok_strat, err_strat = validate_ws_inference_payload({"text": "hi", "strategy": "unknown"})
    assert ok_strat is False and "Unsupported" in str(err_strat)

    ok_big, err_big = validate_ws_inference_payload({"image_base64": "a" * 100}, max_b64_chars=50)
    assert ok_big is False and "budget" in str(err_big)
