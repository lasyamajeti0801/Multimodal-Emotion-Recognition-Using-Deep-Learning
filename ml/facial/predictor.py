"""Facial emotion inference service with checkpoint loading and Grad-CAM XAI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ml.common.config import get_ml_config
from ml.common.taxonomy import EMOTION_LABELS, IDX_TO_LABEL
from ml.facial.detector import decode_image_bytes, detect_and_preprocess_face
from ml.facial.gradcam import compute_gradcam_heatmap, render_gradcam_overlay_base64
from ml.facial.landmarks import extract_facial_geometry
from ml.facial.model import FacialSEResNet


@dataclass
class FacialPrediction:
    """Structured facial emotion recognition output."""

    emotion: str
    confidence: float
    probabilities: dict[str, float]
    face_detected: bool
    face_box: dict[str, int] | None
    gradcam_overlay: str | None
    facial_geometry: dict[str, Any] | None
    embedding: list[float]
    model_name: str
    checkpoint_loaded: bool
    latency_ms: float


class FacialEmotionPredictor:
    """Loads FacialSEResNet and performs real-time or single-image inference."""

    def __init__(self, checkpoint_path: Path | None = None, device: str | None = None) -> None:
        cfg = get_ml_config()
        self.device = torch.device(device or cfg.device)
        self.checkpoint_path = checkpoint_path or (cfg.checkpoints_dir / "facial_se_cnn.pt")
        self.model = FacialSEResNet(
            in_channels=cfg.face_channels,
            embedding_dim=cfg.embedding_dim,
        ).to(self.device)
        self.checkpoint_loaded = False
        self.temperature = 1.0

        if self.checkpoint_path.exists():
            state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
                self.temperature = float(state.get("temperature", 1.0))
            else:
                self.model.load_state_dict(state)
            self.checkpoint_loaded = True
        self.model.eval()

    def predict_image_bytes(self, image_bytes: bytes, include_xai: bool = True) -> FacialPrediction:
        bgr = decode_image_bytes(image_bytes)
        return self.predict_bgr(bgr, include_xai=include_xai)

    def predict_bgr(self, image_bgr: np.ndarray, include_xai: bool = True) -> FacialPrediction:
        t0 = time.perf_counter()
        det = detect_and_preprocess_face(image_bgr)
        tensor = torch.from_numpy(det.tensor_input).unsqueeze(0).to(self.device)  # (1, 1, 48, 48)

        with torch.no_grad():
            logits, emb = self.model(tensor, return_embedding=True)
            probs_t = F.softmax(logits / max(self.temperature, 1e-3), dim=1)[0]

        probs_np = probs_t.cpu().numpy()
        top_idx = int(np.argmax(probs_np))
        emotion = IDX_TO_LABEL[top_idx]
        confidence = float(probs_np[top_idx])
        prob_map = {label: round(float(probs_np[i]), 6) for i, label in enumerate(EMOTION_LABELS)}

        overlay: str | None = None
        geometry: dict[str, Any] | None = None
        if include_xai:
            heatmap = compute_gradcam_heatmap(self.model, tensor, target_class=top_idx)
            overlay = render_gradcam_overlay_base64(det.gray_48x48, heatmap)
            geometry = extract_facial_geometry(det.gray_48x48).to_dict()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return FacialPrediction(
            emotion=emotion,
            confidence=round(confidence, 6),
            probabilities=prob_map,
            face_detected=det.face_detected,
            face_box=det.box,
            gradcam_overlay=overlay,
            facial_geometry=geometry,
            embedding=[round(float(v), 6) for v in emb[0].cpu().tolist()],
            model_name="FacialSEResNet (PyTorch)",
            checkpoint_loaded=self.checkpoint_loaded,
            latency_ms=round(elapsed_ms, 2),
        )

    def to_api_dict(self, pred: FacialPrediction) -> dict[str, Any]:
        return {
            "modality": "facial",
            "emotion": pred.emotion,
            "confidence": pred.confidence,
            "probabilities": pred.probabilities,
            "face_detected": pred.face_detected,
            "face_box": pred.face_box,
            "gradcam_overlay": pred.gradcam_overlay,
            "facial_geometry": pred.facial_geometry,
            "model_name": pred.model_name,
            "checkpoint_loaded": pred.checkpoint_loaded,
            "latency_ms": pred.latency_ms,
        }
