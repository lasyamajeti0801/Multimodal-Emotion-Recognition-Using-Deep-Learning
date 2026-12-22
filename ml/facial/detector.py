"""Face detection, ROI extraction, and grayscale normalization using OpenCV."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FaceDetectionResult:
    """Detected face crop, normalized 48x48 float array, and bounding box metadata."""

    face_detected: bool
    box: dict[str, int] | None
    gray_48x48: np.ndarray  # shape (48, 48), uint8
    tensor_input: np.ndarray  # shape (1, 48, 48), float32 in [0, 1]


_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_FACE_CASCADE = cv2.CascadeClassifier(_CASCADE_PATH)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw PNG/JPEG/WebP bytes into a BGR OpenCV image array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode image bytes; provide a valid PNG, JPEG, or WebP image.")
    return bgr


def detect_and_preprocess_face(
    image_bgr: np.ndarray,
    target_size: int = 48,
    apply_clahe: bool = True,
) -> FaceDetectionResult:
    """Detect the largest frontal face and extract a normalized grayscale tensor.

    If the input is already a small tightly-cropped face (e.g., 48x48 FER-2013 tile)
    or Haar cascade misses a profile angle, falls back cleanly to a centered crop
    while explicitly setting ``face_detected=False`` when no cascade box was found.
    """
    if image_bgr.ndim == 2:
        gray = image_bgr
    elif image_bgr.ndim == 3:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Expected a 2D grayscale or 3D BGR image array.")

    h, w = gray.shape[:2]
    face_detected = False
    box: dict[str, int] | None = None

    if min(h, w) >= 64 and not _FACE_CASCADE.empty():
        faces = _FACE_CASCADE.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(30, 30),
        )
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            face_detected = True
            box = {"x": int(x), "y": int(y), "width": int(fw), "height": int(fh)}
            roi = gray[y : y + fh, x : x + fw]
        else:
            roi = _center_square_crop(gray)
    else:
        # Tightly cropped FER-2013-style patch (e.g., 48x48)
        roi = _center_square_crop(gray)
        if h == target_size and w == target_size:
            face_detected = True
            box = {"x": 0, "y": 0, "width": int(w), "height": int(h)}

    resized = cv2.resize(roi, (target_size, target_size), interpolation=cv2.INTER_AREA)
    if apply_clahe:
        resized = _CLAHE.apply(resized)

    tensor_input = (resized.astype(np.float32) / 255.0)[None, :, :]
    return FaceDetectionResult(
        face_detected=face_detected,
        box=box,
        gray_48x48=resized,
        tensor_input=tensor_input,
    )


def _center_square_crop(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return gray[y0 : y0 + side, x0 : x0 + side]
