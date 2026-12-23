"""Batched facial emotion inference helper for fast dataset evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.facial.detector import detect_and_preprocess_face
from ml.facial.model import FacialSEResNet


def predict_facial_batch(
    model: FacialSEResNet,
    bgr_images: list[np.ndarray],
    temperature: float = 1.0,
    batch_size: int = 32,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference over a list of BGR images.

    Returns ``(probabilities (N, 7), embeddings (N, 128))``.
    """
    if not bgr_images:
        return np.zeros((0, 7), dtype=np.float32), np.zeros((0, 128), dtype=np.float32)

    tensors = [detect_and_preprocess_face(img).tensor_input for img in bgr_images]
    x_all = torch.from_numpy(np.stack(tensors, axis=0)).to(device)

    model.eval()
    probs_chunks: list[np.ndarray] = []
    emb_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_all), batch_size):
            xb = x_all[start : start + batch_size]
            logits, emb = model(xb, return_embedding=True)
            probs = F.softmax(logits / max(temperature, 1e-3), dim=1)
            probs_chunks.append(probs.cpu().numpy())
            emb_chunks.append(emb.cpu().numpy())

    return np.vstack(probs_chunks), np.vstack(emb_chunks)
