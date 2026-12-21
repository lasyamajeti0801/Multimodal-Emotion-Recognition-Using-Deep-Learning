"""Optional Hugging Face Transformer encoder for Text Emotion Recognition."""

from __future__ import annotations

from typing import Any

import numpy as np

from ml.common.taxonomy import EMOTION_LABELS, map_dataset_label


class HFTransformerEmotionWrapper:
    """Wraps a Hugging Face sequence classifier when locally cached or enabled."""

    def __init__(self, model_name: str, local_files_only: bool = True) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            output_hidden_states=True,
            output_attentions=True,
        )
        self.model.eval()
        self.id2label = getattr(self.model.config, "id2label", {})

    def predict(self, text: str) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits[0], dim=-1).cpu().numpy()

        canonical = {label: 0.0 for label in EMOTION_LABELS}
        for idx, raw_name in self.id2label.items():
            mapped = map_dataset_label("meld", str(raw_name)) or map_dataset_label("goemotions", str(raw_name))
            if mapped in canonical:
                canonical[mapped] += float(probs[int(idx)])

        total = max(sum(canonical.values()), 1e-8)
        canonical = {k: round(v / total, 6) for k, v in canonical.items()}

        # Extract CLS attention weights from last layer as token attributions
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        token_scores = []
        if outputs.attentions:
            last_attn = outputs.attentions[-1][0].mean(dim=0)[0].cpu().numpy()  # CLS -> tokens
            norm = last_attn / max(float(np.sum(last_attn)), 1e-8)
            for tok, w in zip(tokens, norm, strict=False):
                if tok not in {"<s>", "</s>", "[CLS]", "[SEP]", "<pad>"}:
                    token_scores.append({"token": tok.replace("Ġ", ""), "weight": round(float(w), 4)})

        hidden = outputs.hidden_states[-1][0, 0, :128].cpu().numpy()
        return {
            "probabilities": canonical,
            "token_attributions": token_scores,
            "embedding": [round(float(v), 6) for v in hidden.tolist()],
        }
