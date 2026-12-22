"""Text emotion inference service combining Transformer (when cached) and BiGRU-Attention."""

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
from ml.text.model import TextBiGRUAttention
from ml.text.occlusion_xai import compute_token_occlusion_saliency
from ml.text.preprocessor import SimpleWordTokenizer


@dataclass
class TextPrediction:
    """Structured text emotion prediction and token-level XAI payload."""

    emotion: str
    confidence: float
    probabilities: dict[str, float]
    tokens: list[str]
    token_attributions: list[dict[str, Any]]
    embedding: list[float]
    model_name: str
    checkpoint_loaded: bool
    latency_ms: float


class TextEmotionPredictor:
    """Runs Text Emotion Recognition with token-level attribution."""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        device: str | None = None,
        try_hf_transformer: bool = True,
    ) -> None:
        cfg = get_ml_config()
        self.cfg = cfg
        self.device = torch.device(device or cfg.device)
        self.checkpoint_path = checkpoint_path or (cfg.checkpoints_dir / "text_bigru_attn.pt")
        self.tokenizer = SimpleWordTokenizer(max_length=cfg.text_max_length)
        self.model = TextBiGRUAttention(
            vocab_size=cfg.text_vocab_size,
            embedding_dim=cfg.embedding_dim,
        ).to(self.device)
        self.checkpoint_loaded = False
        self.temperature = 1.0
        self.hf_wrapper = None

        if self.checkpoint_path.exists():
            state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            vocab = state.get("vocab")
            if isinstance(vocab, dict):
                self.tokenizer = SimpleWordTokenizer(vocab=vocab, max_length=cfg.text_max_length)
                self.model = TextBiGRUAttention(
                    vocab_size=max(len(vocab), cfg.text_vocab_size),
                    embedding_dim=cfg.embedding_dim,
                ).to(self.device)
            self.model.load_state_dict(state["model_state_dict"])
            self.temperature = float(state.get("temperature", 1.0))
            self.checkpoint_loaded = True
        self.model.eval()

        if try_hf_transformer:
            try:
                from ml.text.transformer_model import HFTransformerEmotionWrapper

                self.hf_wrapper = HFTransformerEmotionWrapper(
                    cfg.hf_text_model,
                    local_files_only=not cfg.enable_hf_download,
                )
            except Exception:
                self.hf_wrapper = None

    def predict(
        self,
        text: str,
        include_xai: bool = True,
        xai_method: str = "attention",
    ) -> TextPrediction:
        if not text or not text.strip():
            raise ValueError("Input text must be non-empty.")

        t0 = time.perf_counter()

        # Use Transformer directly if cached/enabled AND no fine-tuned local BiGRU checkpoint overrides it,
        # or always prefer local checkpoint when trained so metrics match benchmarked models cleanly.
        if self.hf_wrapper is not None and not self.checkpoint_loaded:
            hf_out = self.hf_wrapper.predict(text)
            probs_map = hf_out["probabilities"]
            top_emotion = max(probs_map, key=lambda k: probs_map[k])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return TextPrediction(
                emotion=top_emotion,
                confidence=round(float(probs_map[top_emotion]), 6),
                probabilities=probs_map,
                tokens=self.tokenizer.tokenize(text),
                token_attributions=hf_out["token_attributions"] if include_xai else [],
                embedding=hf_out["embedding"],
                model_name=f"Transformer ({self.cfg.hf_text_model})",
                checkpoint_loaded=True,
                latency_ms=round(elapsed_ms, 2),
            )

        ids, tokens = self.tokenizer.encode(text)
        id_tensor = torch.tensor([ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits, emb, attn_w = self.model(id_tensor, return_details=True)
            probs = F.softmax(logits / max(self.temperature, 1e-3), dim=1)[0]

        probs_np = probs.cpu().numpy()
        top_idx = int(np.argmax(probs_np))
        emotion = IDX_TO_LABEL[top_idx]
        confidence = float(probs_np[top_idx])
        prob_map = {label: round(float(probs_np[i]), 6) for i, label in enumerate(EMOTION_LABELS)}

        attributions: list[dict[str, Any]] = []
        if include_xai and tokens:
            if xai_method == "occlusion":
                attributions = compute_token_occlusion_saliency(
                    text,
                    predict_probs_fn=lambda t: self.predict(t, include_xai=False).probabilities
                    if t.strip()
                    else {label: 1.0 / len(EMOTION_LABELS) for label in EMOTION_LABELS},
                    target_emotion=emotion,
                )
            else:
                weights = attn_w[0, : len(tokens)].cpu().numpy()
                w_sum = max(float(np.sum(weights)), 1e-8)
                for tok, w in zip(tokens, weights / w_sum, strict=False):
                    attributions.append({"token": tok, "weight": round(float(w), 4)})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TextPrediction(
            emotion=emotion,
            confidence=round(confidence, 6),
            probabilities=prob_map,
            tokens=tokens,
            token_attributions=attributions,
            embedding=[round(float(v), 6) for v in emb[0].cpu().tolist()],
            model_name="TextBiGRUAttention (PyTorch)",
            checkpoint_loaded=self.checkpoint_loaded,
            latency_ms=round(elapsed_ms, 2),
        )

    def to_api_dict(self, pred: TextPrediction) -> dict[str, Any]:
        return {
            "modality": "text",
            "emotion": pred.emotion,
            "confidence": pred.confidence,
            "probabilities": pred.probabilities,
            "tokens": pred.tokens,
            "token_attributions": pred.token_attributions,
            "model_name": pred.model_name,
            "checkpoint_loaded": pred.checkpoint_loaded,
            "latency_ms": pred.latency_ms,
        }
