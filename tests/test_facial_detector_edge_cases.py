"""Edge-case tests for OpenCV face detection and ROI preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from ml.facial.detector import decode_image_bytes, detect_and_preprocess_face


def test_decode_invalid_image_bytes_raises() -> None:
    with pytest.raises(ValueError, match="Unable to decode"):
        decode_image_bytes(b"corrupted-not-an-image")


def test_detect_rejects_invalid_ndim() -> None:
    with pytest.raises(ValueError, match="Expected a 2D grayscale or 3D BGR"):
        detect_and_preprocess_face(np.zeros((1, 48, 48, 3), dtype=np.uint8))


def test_tightly_cropped_48x48_grayscale_sets_box_and_normalizes() -> None:
    tile = np.full((48, 48), 128, dtype=np.uint8)
    res_no_clahe = detect_and_preprocess_face(tile, target_size=48, apply_clahe=False)
    assert res_no_clahe.face_detected is True
    assert res_no_clahe.box == {"x": 0, "y": 0, "width": 48, "height": 48}
    assert res_no_clahe.tensor_input.shape == (1, 48, 48)
    assert float(res_no_clahe.tensor_input.max()) <= 1.0
