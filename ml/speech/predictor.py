"""Speech emotion inference service with acoustic feature attribution."""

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
from ml.speech.features import extract_acoustic_features, load_audio_bytes
from ml.speech.model import SpeechCNNBiLSTM


@dataclass
class SpeechPrediction:
    """Structured speech emotion prediction and acoustic XAI bundle."""

    emotion: str
    confidence: float
    probabilities: dict[str, float]
    acoustic_summary: dict[str, float]
    mel_preview: list[list[float]]
    waveform_preview: list[float]
    temporal_attention: list[float]
    feature_importance: dict[str, float]
    embedding: list[float]
    model_name: str
    checkpoint_loaded: bool
    latency_ms: float


class SpeechEmotionPredictor:
    """Loads SpeechCNNBiLSTM and runs audio inference + gradient feature attribution."""

    def __init__(self, checkpoint_path: Path | None = None, device: str | None = None) -> None:
        cfg = get_ml_config()
        self.cfg = cfg
        self.device = torch.device(device or cfg.device)
        self.checkpoint_path = checkpoint_path or (cfg.checkpoints_dir / "speech_cnn_bilstm.pt")
        in_features = cfg.n_mfcc + cfg.n_mels + 11  # 40 + 64 + (6 prosody + 5 contrast) = 115
        self.model = SpeechCNNBiLSTM(
            in_features=in_features,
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

    def predict_audio_bytes(self, audio_bytes: bytes, include_xai: bool = True) -> SpeechPrediction:
        waveform = load_audio_bytes(
            audio_bytes,
            target_sr=self.cfg.sample_rate,
            duration_sec=self.cfg.audio_duration_sec,
        )
        return self.predict_waveform(waveform, include_xai=include_xai)

    def predict_waveform(self, waveform: np.ndarray, include_xai: bool = True) -> SpeechPrediction:
        t0 = time.perf_counter()
        feats = extract_acoustic_features(
            waveform,
            sample_rate=self.cfg.sample_rate,
            n_mfcc=self.cfg.n_mfcc,
            n_mels=self.cfg.n_mels,
            hop_length=self.cfg.hop_length,
            n_fft=self.cfg.n_fft,
        )
        x_tensor = torch.from_numpy(feats.feature_matrix).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, emb, attn_w = self.model(x_tensor, return_details=True)
            probs = F.softmax(logits / max(self.temperature, 1e-3), dim=1)[0]

        probs_np = probs.cpu().numpy()
        top_idx = int(np.argmax(probs_np))
        emotion = IDX_TO_LABEL[top_idx]
        confidence = float(probs_np[top_idx])
        prob_map = {label: round(float(probs_np[i]), 6) for i, label in enumerate(EMOTION_LABELS)}

        feat_imp: dict[str, float] = {}
        if include_xai:
            feat_imp = self._compute_feature_group_saliency(x_tensor, top_idx)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SpeechPrediction(
            emotion=emotion,
            confidence=round(confidence, 6),
            probabilities=prob_map,
            acoustic_summary=feats.summary,
            mel_preview=feats.mel_preview,
            waveform_preview=feats.waveform_preview,
            temporal_attention=[round(float(w), 4) for w in attn_w[0].cpu().tolist()],
            feature_importance=feat_imp,
            embedding=[round(float(v), 6) for v in emb[0].cpu().tolist()],
            model_name="SpeechCNNBiLSTM (PyTorch + Librosa)",
            checkpoint_loaded=self.checkpoint_loaded,
            latency_ms=round(elapsed_ms, 2),
        )

    def _compute_feature_group_saliency(self, x_tensor: torch.Tensor, target_class: int) -> dict[str, float]:
        """Compute input-gradient energy across MFCC, Log-Mel, Prosody, and Spectral Contrast."""
        inp = x_tensor.clone().detach().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inp)
        logits[0, target_class].backward()
        grad = inp.grad[0].abs().mean(dim=1).detach().cpu().numpy()

        n_mfcc = self.cfg.n_mfcc
        n_mel = self.cfg.n_mels
        groups = {
            "mfcc": float(np.mean(grad[:n_mfcc])),
            "mel_spectrogram": float(np.mean(grad[n_mfcc : n_mfcc + n_mel])),
            "prosody_pitch_energy": float(np.mean(grad[n_mfcc + n_mel : n_mfcc + n_mel + 6])),
            "spectral_contrast": float(np.mean(grad[n_mfcc + n_mel + 6 :])),
        }
        total = max(sum(groups.values()), 1e-8)
        return {k: round(v / total, 4) for k, v in groups.items()}

    def to_api_dict(self, pred: SpeechPrediction) -> dict[str, Any]:
        return {
            "modality": "speech",
            "emotion": pred.emotion,
            "confidence": pred.confidence,
            "probabilities": pred.probabilities,
            "acoustic_summary": pred.acoustic_summary,
            "mel_preview": pred.mel_preview,
            "waveform_preview": pred.waveform_preview,
            "temporal_attention": pred.temporal_attention,
            "feature_importance": pred.feature_importance,
            "model_name": pred.model_name,
            "checkpoint_loaded": pred.checkpoint_loaded,
            "latency_ms": pred.latency_ms,
        }
