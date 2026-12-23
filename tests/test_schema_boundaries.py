"""Boundary validation tests for Pydantic v2 backend API schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.schemas.emotion import HealthResponse, TextInferenceRequest


def test_text_inference_request_bounds_and_xai_literals() -> None:
    req = TextInferenceRequest(text="Happy to finish!", xai_method="occlusion", save_history=False)
    assert req.xai_method == "occlusion"
    assert req.save_history is False

    with pytest.raises(ValidationError):
        TextInferenceRequest(text="")

    with pytest.raises(ValidationError):
        TextInferenceRequest(text="valid", xai_method="invalid_mode")  # type: ignore[arg-type]


def test_health_response_defaults_extra_dict() -> None:
    resp = HealthResponse(
        status="ok",
        app_name="MER",
        version="1.0.0",
        database_connected=True,
        checkpoints={"facial": True},
        emotion_labels=["happy"],
        benchmarks_available=True,
    )
    assert resp.extra == {}
