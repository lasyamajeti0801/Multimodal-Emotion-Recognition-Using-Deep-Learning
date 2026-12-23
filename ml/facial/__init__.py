"""Facial Emotion Recognition pipeline: detection, PyTorch SE-CNN, TF baseline, Grad-CAM."""

from ml.facial.batch import predict_facial_batch
from ml.facial.detector import FaceDetectionResult, detect_and_preprocess_face
from ml.facial.gradcam import compute_gradcam_heatmap, render_gradcam_overlay_base64
from ml.facial.landmarks import FacialGeometryMetrics, extract_facial_geometry
from ml.facial.model import FacialSEResNet
from ml.facial.predictor import FacialEmotionPredictor

__all__ = [
    "FaceDetectionResult",
    "FacialEmotionPredictor",
    "FacialGeometryMetrics",
    "FacialSEResNet",
    "compute_gradcam_heatmap",
    "detect_and_preprocess_face",
    "extract_facial_geometry",
    "predict_facial_batch",
    "render_gradcam_overlay_base64",
]
