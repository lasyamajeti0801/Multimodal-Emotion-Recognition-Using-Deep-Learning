"""Facial Emotion Recognition pipeline: detection, PyTorch SE-CNN, TF baseline, Grad-CAM."""

from ml.facial.detector import FaceDetectionResult, detect_and_preprocess_face
from ml.facial.gradcam import compute_gradcam_heatmap, render_gradcam_overlay_base64
from ml.facial.model import FacialSEResNet
from ml.facial.predictor import FacialEmotionPredictor

__all__ = [
    "FaceDetectionResult",
    "FacialEmotionPredictor",
    "FacialSEResNet",
    "compute_gradcam_heatmap",
    "detect_and_preprocess_face",
    "render_gradcam_overlay_base64",
]
