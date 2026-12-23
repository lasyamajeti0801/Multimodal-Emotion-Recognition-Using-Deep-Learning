"""Multimodal emotion fusion models (Attention, Feature-Level, Decision-Level) and XAI."""

from ml.fusion.models import (
    DecisionLevelFusion,
    FeatureConcatFusionNet,
    GatedAttentionFusionNet,
)
from ml.fusion.predictor import MultimodalFusionPredictor, MultimodalPrediction
from ml.fusion.shapley_xai import compute_exact_modality_shapley, normalize_shapley_shares

__all__ = [
    "DecisionLevelFusion",
    "FeatureConcatFusionNet",
    "GatedAttentionFusionNet",
    "MultimodalFusionPredictor",
    "MultimodalPrediction",
    "compute_exact_modality_shapley",
    "normalize_shapley_shares",
]
