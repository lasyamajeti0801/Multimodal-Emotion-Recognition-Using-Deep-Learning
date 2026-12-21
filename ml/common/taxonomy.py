"""Canonical 7-class Ekman emotion taxonomy and dataset-specific label mappings."""

from __future__ import annotations

from typing import Final

EMOTION_LABELS: Final[list[str]] = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise",
]

NUM_CLASSES: Final[int] = len(EMOTION_LABELS)
LABEL_TO_IDX: Final[dict[str, int]] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
IDX_TO_LABEL: Final[dict[int, str]] = {idx: label for idx, label in enumerate(EMOTION_LABELS)}

EMOTION_COLORS: Final[dict[str, str]] = {
    "angry": "#ef4444",
    "disgust": "#84cc16",
    "fear": "#a855f7",
    "happy": "#f59e0b",
    "neutral": "#64748b",
    "sad": "#3b82f6",
    "surprise": "#06b6d4",
}

FER2013_MAP: Final[dict[str, str]] = {
    "0": "angry",
    "1": "disgust",
    "2": "fear",
    "3": "happy",
    "4": "sad",
    "5": "surprise",
    "6": "neutral",
    "angry": "angry",
    "anger": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}

# RAVDESS filename third token: 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised
RAVDESS_MAP: Final[dict[str, str]] = {
    "01": "neutral",
    "02": "neutral",  # calm folded into neutral for 7-class alignment
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
    "neutral": "neutral",
    "calm": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fearful": "fear",
    "fear": "fear",
    "disgust": "disgust",
    "surprised": "surprise",
    "surprise": "surprise",
}

CREMAD_MAP: Final[dict[str, str]] = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

MELD_MAP: Final[dict[str, str]] = {
    "anger": "angry",
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "joy": "happy",
    "happy": "happy",
    "neutral": "neutral",
    "sadness": "sad",
    "sad": "sad",
    "surprise": "surprise",
}

# GoEmotions 28-label -> Ekman 6 + neutral mapping (per Google Research ekman_mapping.json)
GOEMOTIONS_MAP: Final[dict[str, str]] = {
    "anger": "angry",
    "annoyance": "angry",
    "disapproval": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "nervousness": "fear",
    "admiration": "happy",
    "amusement": "happy",
    "approval": "happy",
    "caring": "happy",
    "desire": "happy",
    "excitement": "happy",
    "gratitude": "happy",
    "joy": "happy",
    "love": "happy",
    "optimism": "happy",
    "pride": "happy",
    "relief": "happy",
    "neutral": "neutral",
    "disappointment": "sad",
    "embarrassment": "sad",
    "grief": "sad",
    "remorse": "sad",
    "sadness": "sad",
    "confusion": "surprise",
    "curiosity": "surprise",
    "realization": "surprise",
    "surprise": "surprise",
}

DATASET_MAPPINGS: Final[dict[str, dict[str, str]]] = {
    "fer2013": FER2013_MAP,
    "ravdess": RAVDESS_MAP,
    "cremad": CREMAD_MAP,
    "meld": MELD_MAP,
    "goemotions": GOEMOTIONS_MAP,
}


def map_dataset_label(dataset_name: str, raw_label: str | int) -> str | None:
    """Map a dataset-specific label to the canonical 7-emotion label space.

    Returns ``None`` if the label cannot be mapped cleanly.
    """
    key = dataset_name.strip().lower().replace("-", "")
    raw_str = str(raw_label).strip()
    if key == "cremad":
        return CREMAD_MAP.get(raw_str.upper())

    mapping = DATASET_MAPPINGS.get(key)
    if mapping is None:
        normalized = raw_str.lower()
        return normalized if normalized in LABEL_TO_IDX else None

    return mapping.get(raw_str.lower()) or mapping.get(raw_str)
