"""Unit tests for backend upload payload guards."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from backend.app.core.upload_guards import IMAGE_EXTENSIONS, validate_upload_payload


def test_valid_upload_passes() -> None:
    validate_upload_payload(b"png-bytes", "face.png", IMAGE_EXTENSIONS, max_bytes=1024, kind_label="image")


def test_empty_oversize_and_bad_ext_raise_expected_http_codes() -> None:
    with pytest.raises(HTTPException) as empty_exc:
        validate_upload_payload(b"", "a.png", IMAGE_EXTENSIONS, max_bytes=100, kind_label="image")
    assert empty_exc.value.status_code == 400

    with pytest.raises(HTTPException) as big_exc:
        validate_upload_payload(b"x" * 200, "a.png", IMAGE_EXTENSIONS, max_bytes=100, kind_label="image")
    assert big_exc.value.status_code == 413

    with pytest.raises(HTTPException) as ext_exc:
        validate_upload_payload(b"data", "malware.exe", IMAGE_EXTENSIONS, max_bytes=1024, kind_label="image")
    assert ext_exc.value.status_code == 415
