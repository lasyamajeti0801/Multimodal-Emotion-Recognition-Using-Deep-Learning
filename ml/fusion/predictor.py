"""Multimodal Fusion inference orchestrator with missing-modality handling and XAI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ml.common.config import get_ml_config
from ml.common.taxonomy import EMOTION_LABELS, IDX_TO_LABEL, NUM_CLASSES
from ml.facial.predictor import FacialEmotionPredictor, FacialPrediction
from ml.fusion.models import DecisionLevelFusion, FeatureConcatFusionNet, GatedAttentionFusionNet
from ml.fusion.shapley_xai import compute_exact_modality_shapley, normalize_shapley_shares
from ml.speech.predictor import SpeechEmotionPredictor, SpeechPrediction
from ml.text.predictor import TextEmotionPredictor, TextPrediction


@dataclass
class MultimodalPrediction:
    """Complete multimodal inference result across fusion strategies and XAI."""

    emotion: str
    confidence: float
    probabilities: dict[str, float]
    active_modalities: list[str]
    missing_modalities: list[str]
    fusion_strategy: str
    modality_weights: dict[str, float]
    shapley_values: dict[str, float]
    shapley_shares: dict[str, float]
    cross_modal_attention: list[list[float]]
    uncertainty_entropy: float
    confidence_tier: str
    explanation_summary: str
    strategy_comparison: dict[str, dict[str, Any]]
    unimodal_outputs: dict[str, Any]
    checkpoint_loaded: bool
    latency_ms: float


class MultimodalFusionPredictor:
    """Coordinates facial, speech, and text predictors with fusion heads."""

    def __init__(
        self,
        facial_predictor: FacialEmotionPredictor | None = None,
        speech_predictor: SpeechEmotionPredictor | None = None,
        text_predictor: TextEmotionPredictor | None = None,
        attention_ckpt: Path | None = None,
        feature_ckpt: Path | None = None,
        device: str | None = None,
    ) -> None:
        cfg = get_ml_config()
        self.cfg = cfg
        self.device = torch.device(device or cfg.device)

        self.facial = facial_predictor or FacialEmotionPredictor(device=str(self.device))
        self.speech = speech_predictor or SpeechEmotionPredictor(device=str(self.device))
        self.text = text_predictor or TextEmotionPredictor(device=str(self.device))

        self.attention_model = GatedAttentionFusionNet(embedding_dim=cfg.embedding_dim).to(self.device)
        self.feature_model = FeatureConcatFusionNet(embedding_dim=cfg.embedding_dim).to(self.device)
        self.decision_fusion = DecisionLevelFusion()

        self.attention_ckpt = attention_ckpt or (cfg.checkpoints_dir / "fusion_gated_attention.pt")
        self.feature_ckpt = feature_ckpt or (cfg.checkpoints_dir / "fusion_feature_concat.pt")
        self.checkpoint_loaded = False
        self.temperature = 1.0

        if self.attention_ckpt.exists():
            state = torch.load(self.attention_ckpt, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and "model_state_dict" in state:
                self.attention_model.load_state_dict(state["model_state_dict"])
                self.temperature = float(state.get("temperature", 1.0))
            else:
                self.attention_model.load_state_dict(state)
            self.checkpoint_loaded = True

        if self.feature_ckpt.exists():
            state_f = torch.load(self.feature_ckpt, map_location=self.device, weights_only=True)
            if isinstance(state_f, dict) and "model_state_dict" in state_f:
                self.feature_model.load_state_dict(state_f["model_state_dict"])
            else:
                self.feature_model.load_state_dict(state_f)

        self.attention_model.eval()
        self.feature_model.eval()

    def predict(
        self,
        image_bytes: bytes | None = None,
        image_bgr: np.ndarray | None = None,
        audio_bytes: bytes | None = None,
        audio_waveform: np.ndarray | None = None,
        text: str | None = None,
        strategy: str = "attention",
        include_xai: bool = True,
    ) -> MultimodalPrediction:
        """Fuse any non-empty subset of facial, speech, and text inputs."""
        if image_bytes is None and image_bgr is None and audio_bytes is None and audio_waveform is None and not (text and text.strip()):
            raise ValueError("Provide at least one modality (image, audio, or text).")

        t0 = time.perf_counter()
        dim = self.cfg.embedding_dim

        face_pred: FacialPrediction | None = None
        speech_pred: SpeechPrediction | None = None
        text_pred: TextPrediction | None = None

        if image_bytes is not None:
            face_pred = self.facial.predict_image_bytes(image_bytes, include_xai=include_xai)
        elif image_bgr is not None:
            face_pred = self.facial.predict_bgr(image_bgr, include_xai=include_xai)

        if audio_bytes is not None:
            speech_pred = self.speech.predict_audio_bytes(audio_bytes, include_xai=include_xai)
        elif audio_waveform is not None:
            speech_pred = self.speech.predict_waveform(audio_waveform, include_xai=include_xai)

        if text is not None and text.strip():
            text_pred = self.text.predict(text, include_xai=include_xai)

        active_modalities: list[str] = []
        missing_modalities: list[str] = []
        for name, pred in [("facial", face_pred), ("speech", speech_pred), ("text", text_pred)]:
            if pred is not None:
                active_modalities.append(name)
            else:
                missing_modalities.append(name)

        e_v = torch.tensor(face_pred.embedding if face_pred else [0.0] * dim, dtype=torch.float32, device=self.device).unsqueeze(0)
        e_a = torch.tensor(speech_pred.embedding if speech_pred else [0.0] * dim, dtype=torch.float32, device=self.device).unsqueeze(0)
        e_t = torch.tensor(text_pred.embedding if text_pred else [0.0] * dim, dtype=torch.float32, device=self.device).unsqueeze(0)

        mask = torch.tensor(
            [[1.0 if face_pred else 0.0, 1.0 if speech_pred else 0.0, 1.0 if text_pred else 0.0]],
            dtype=torch.float32,
            device=self.device,
        )
        confs = torch.tensor(
            [[
                face_pred.confidence if face_pred else 0.0,
                speech_pred.confidence if speech_pred else 0.0,
                text_pred.confidence if text_pred else 0.0,
            ]],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            attn_logits, mod_weights, cross_attn = self.attention_model(e_v, e_a, e_t, mask, confs)
            attn_probs = F.softmax(attn_logits / max(self.temperature, 1e-3), dim=1)[0].cpu().numpy()

            feat_logits = self.feature_model(e_v, e_a, e_t, mask)
            feat_probs = F.softmax(feat_logits, dim=1)[0].cpu().numpy()

        probs_for_decision = [
            np.array([face_pred.probabilities[lbl] for lbl in EMOTION_LABELS]) if face_pred else None,
            np.array([speech_pred.probabilities[lbl] for lbl in EMOTION_LABELS]) if speech_pred else None,
            np.array([text_pred.probabilities[lbl] for lbl in EMOTION_LABELS]) if text_pred else None,
        ]
        dec_probs, dec_weights = self.decision_fusion.fuse(probs_for_decision, entropy_weighting=True)

        # Blend neural attention logits with calibrated decision distribution if attention checkpoint is untrained
        if not self.checkpoint_loaded:
            attn_probs = 0.25 * attn_probs + 0.75 * dec_probs
            attn_probs /= max(float(np.sum(attn_probs)), 1e-8)

        strategy_norm = strategy.lower().strip()
        if strategy_norm == "feature":
            final_probs = feat_probs
            chosen_strategy = "feature_concat"
        elif strategy_norm == "decision":
            final_probs = dec_probs
            chosen_strategy = "decision_late"
        else:
            final_probs = attn_probs
            chosen_strategy = "gated_attention"

        top_idx = int(np.argmax(final_probs))
        final_emotion = IDX_TO_LABEL[top_idx]
        final_conf = float(final_probs[top_idx])
        prob_map = {label: round(float(final_probs[i]), 6) for i, label in enumerate(EMOTION_LABELS)}

        # Epistemic uncertainty via normalized Shannon entropy in [0, 1]
        clipped = np.clip(final_probs, 1e-8, 1.0)
        norm_entropy = float(-np.sum(clipped * np.log(clipped)) / np.log(NUM_CLASSES))
        if final_conf >= 0.70 and norm_entropy < 0.55:
            tier = "high"
        elif final_conf >= 0.45:
            tier = "moderate"
        else:
            tier = "low"

        w_np = mod_weights[0].cpu().numpy() if self.checkpoint_loaded else np.array(dec_weights)
        w_dict = {
            "facial": round(float(w_np[0]), 4),
            "speech": round(float(w_np[1]), 4),
            "text": round(float(w_np[2]), 4),
        }

        unimodal_outputs: dict[str, Any] = {}
        if face_pred:
            unimodal_outputs["facial"] = self.facial.to_api_dict(face_pred)
        if speech_pred:
            unimodal_outputs["speech"] = self.speech.to_api_dict(speech_pred)
        if text_pred:
            unimodal_outputs["text"] = self.text.to_api_dict(text_pred)

        strategy_comparison = {
            "gated_attention": {
                "emotion": IDX_TO_LABEL[int(np.argmax(attn_probs))],
                "confidence": round(float(np.max(attn_probs)), 4),
                "probabilities": {lbl: round(float(attn_probs[i]), 4) for i, lbl in enumerate(EMOTION_LABELS)},
            },
            "feature_concat": {
                "emotion": IDX_TO_LABEL[int(np.argmax(feat_probs))],
                "confidence": round(float(np.max(feat_probs)), 4),
                "probabilities": {lbl: round(float(feat_probs[i]), 4) for i, lbl in enumerate(EMOTION_LABELS)},
            },
            "decision_late": {
                "emotion": IDX_TO_LABEL[int(np.argmax(dec_probs))],
                "confidence": round(float(np.max(dec_probs)), 4),
                "probabilities": {lbl: round(float(dec_probs[i]), 4) for i, lbl in enumerate(EMOTION_LABELS)},
            },
        }

        dominant_mod = max(active_modalities, key=lambda m: w_dict[m])
        explanation = (
            f"Predicted '{final_emotion}' ({final_conf:.1%} confidence, {tier} reliability) via {chosen_strategy} "
            f"using {len(active_modalities)} active modalit{'y' if len(active_modalities) == 1 else 'ies'} "
            f"({', '.join(active_modalities)}). Dominant contribution came from {dominant_mod} "
            f"({w_dict[dominant_mod]:.1%} fusion weight)."
        )
        if missing_modalities:
            explanation += f" Missing modalities ({', '.join(missing_modalities)}) were masked safely."

        shapley_vals: dict[str, float] = {"facial": 0.0, "speech": 0.0, "text": 0.0}
        shapley_shares: dict[str, float] = {"facial": 0.0, "speech": 0.0, "text": 0.0}
        if include_xai:
            active_bits = [1.0 if face_pred else 0.0, 1.0 if speech_pred else 0.0, 1.0 if text_pred else 0.0]
            shapley_vals = compute_exact_modality_shapley(
                self.attention_model,
                e_v,
                e_a,
                e_t,
                active_bits,
                confs,
                target_class=top_idx,
                temperature=self.temperature,
            )
            shapley_shares = normalize_shapley_shares(shapley_vals)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MultimodalPrediction(
            emotion=final_emotion,
            confidence=round(final_conf, 6),
            probabilities=prob_map,
            active_modalities=active_modalities,
            missing_modalities=missing_modalities,
            fusion_strategy=chosen_strategy,
            modality_weights=w_dict,
            shapley_values=shapley_vals,
            shapley_shares=shapley_shares,
            cross_modal_attention=[[round(float(v), 4) for v in row] for row in cross_attn[0].cpu().tolist()],
            uncertainty_entropy=round(norm_entropy, 4),
            confidence_tier=tier,
            explanation_summary=explanation,
            strategy_comparison=strategy_comparison,
            unimodal_outputs=unimodal_outputs,
            checkpoint_loaded=self.checkpoint_loaded,
            latency_ms=round(elapsed_ms, 2),
        )

    def to_api_dict(self, pred: MultimodalPrediction) -> dict[str, Any]:
        return {
            "modality": "multimodal",
            "emotion": pred.emotion,
            "confidence": pred.confidence,
            "probabilities": pred.probabilities,
            "active_modalities": pred.active_modalities,
            "missing_modalities": pred.missing_modalities,
            "fusion_strategy": pred.fusion_strategy,
            "modality_weights": pred.modality_weights,
            "shapley_values": pred.shapley_values,
            "shapley_shares": pred.shapley_shares,
            "cross_modal_attention": pred.cross_modal_attention,
            "uncertainty_entropy": pred.uncertainty_entropy,
            "confidence_tier": pred.confidence_tier,
            "explanation_summary": pred.explanation_summary,
            "strategy_comparison": pred.strategy_comparison,
            "unimodal_outputs": pred.unimodal_outputs,
            "checkpoint_loaded": pred.checkpoint_loaded,
            "latency_ms": pred.latency_ms,
        }
