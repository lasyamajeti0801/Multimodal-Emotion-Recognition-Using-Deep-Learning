"""Grad-CAM spatial explainability for FacialSEResNet."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ml.facial.model import FacialSEResNet


def compute_gradcam_heatmap(
    model: FacialSEResNet,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap matching the spatial input size."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module, _inp, output: torch.Tensor) -> None:
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    h_fwd = model.target_layer.register_forward_hook(forward_hook)
    h_bwd = model.target_layer.register_full_backward_hook(backward_hook)

    was_training = model.training
    model.eval()
    try:
        inp = input_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        cls_idx = int(torch.argmax(logits, dim=1).item()) if target_class is None else int(target_class)
        model.zero_grad(set_to_none=True)
        score = logits[0, cls_idx]
        score.backward()

        if not activations or not gradients:
            return np.zeros(input_tensor.shape[-2:], dtype=np.float32)

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]  # (C, H, W)
        weights = torch.mean(grad, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * act, dim=0)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy().astype(np.float32)
        h_in, w_in = input_tensor.shape[-2:]
        cam_resized = cv2.resize(cam_np, (w_in, h_in), interpolation=cv2.INTER_CUBIC)
        max_val = float(np.max(cam_resized))
        min_val = float(np.min(cam_resized))
        if max_val - min_val > 1e-8:
            cam_resized = (cam_resized - min_val) / (max_val - min_val)
        else:
            cam_resized = np.zeros((h_in, w_in), dtype=np.float32)
        return cam_resized
    finally:
        h_fwd.remove()
        h_bwd.remove()
        if was_training:
            model.train()


def render_gradcam_overlay_base64(gray_48x48: np.ndarray, heatmap: np.ndarray, output_size: int = 192) -> str:
    """Blend Grad-CAM heatmap over grayscale face ROI and encode as a base64 PNG data URL."""
    face_bgr = cv2.cvtColor(cv2.resize(gray_48x48, (output_size, output_size)), cv2.COLOR_GRAY2BGR)
    heat_u8 = np.uint8(np.clip(heatmap, 0.0, 1.0) * 255.0)
    heat_resized = cv2.resize(heat_u8, (output_size, output_size), interpolation=cv2.INTER_CUBIC)
    color_map = cv2.applyColorMap(heat_resized, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(face_bgr, 0.58, color_map, 0.42, 0)
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        return ""
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
