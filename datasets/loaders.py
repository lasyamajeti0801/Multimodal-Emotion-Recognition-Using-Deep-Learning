"""Standardized dataset sample records and public dataset loaders."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ml.common.taxonomy import LABEL_TO_IDX, map_dataset_label


@dataclass(frozen=True)
class DataSample:
    """Unified multimodal sample descriptor across datasets."""

    sample_id: str
    dataset: str
    emotion: str
    label_idx: int
    group_id: str  # Speaker / Actor / Dialogue ID to prevent data leakage
    split_hint: str | None = None
    image_path: str | None = None
    audio_path: str | None = None
    text: str | None = None


def load_ravdess_audio_samples(root_dir: Path) -> list[DataSample]:
    """Load RAVDESS speech WAV files using the 7-part filename schema.

    RAVDESS filename format: ``Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav``
    """
    samples: list[DataSample] = []
    if not root_dir.exists():
        return samples

    for wav_path in sorted(root_dir.rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) != 7:
            continue
        emotion_code = parts[2]
        actor_id = f"ravdess_actor_{parts[6]}"
        emotion = map_dataset_label("ravdess", emotion_code)
        if emotion is None:
            continue
        samples.append(
            DataSample(
                sample_id=f"ravdess_{wav_path.stem}",
                dataset="ravdess",
                emotion=emotion,
                label_idx=LABEL_TO_IDX[emotion],
                group_id=actor_id,
                audio_path=str(wav_path),
            )
        )
    return samples


def load_cremad_audio_samples(root_dir: Path) -> list[DataSample]:
    """Load CREMA-D WAV files using ``ActorID_Sentence_Emotion_Level.wav``."""
    samples: list[DataSample] = []
    if not root_dir.exists():
        return samples

    for wav_path in sorted(root_dir.rglob("*.wav")):
        parts = wav_path.stem.split("_")
        if len(parts) < 3:
            continue
        actor_id = f"cremad_actor_{parts[0]}"
        emotion = map_dataset_label("cremad", parts[2])
        if emotion is None:
            continue
        samples.append(
            DataSample(
                sample_id=f"cremad_{wav_path.stem}",
                dataset="cremad",
                emotion=emotion,
                label_idx=LABEL_TO_IDX[emotion],
                group_id=actor_id,
                audio_path=str(wav_path),
            )
        )
    return samples


def load_fer2013_directory_samples(root_dir: Path) -> list[DataSample]:
    """Load FER-2013 from image-folder layout (``train/<emotion>/*.png`` or ``test/<emotion>/*.png``)."""
    samples: list[DataSample] = []
    if not root_dir.exists():
        return samples

    for img_path in sorted(root_dir.rglob("*")):
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        emotion_dir = img_path.parent.name
        emotion = map_dataset_label("fer2013", emotion_dir)
        if emotion is None:
            continue
        parent_split = img_path.parent.parent.name.lower()
        split_hint = "train" if "train" in parent_split else ("test" if "test" in parent_split else None)
        samples.append(
            DataSample(
                sample_id=f"fer2013_{img_path.stem}",
                dataset="fer2013",
                emotion=emotion,
                label_idx=LABEL_TO_IDX[emotion],
                group_id=f"fer_{img_path.stem}",
                split_hint=split_hint,
                image_path=str(img_path),
            )
        )
    return samples


def load_meld_csv_samples(csv_path: Path, split_hint: str = "train") -> list[DataSample]:
    """Load MELD utterances CSV (``Utterance``, ``Emotion``, ``Dialogue_ID``, ``Utterance_ID``)."""
    samples: list[DataSample] = []
    if not csv_path.exists():
        return samples

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            raw_emotion = row.get("Emotion", "")
            text = (row.get("Utterance") or "").strip()
            emotion = map_dataset_label("meld", raw_emotion)
            if emotion is None or not text:
                continue
            dlg_id = row.get("Dialogue_ID", str(idx))
            utt_id = row.get("Utterance_ID", str(idx))
            samples.append(
                DataSample(
                    sample_id=f"meld_{split_hint}_d{dlg_id}_u{utt_id}",
                    dataset="meld",
                    emotion=emotion,
                    label_idx=LABEL_TO_IDX[emotion],
                    group_id=f"meld_dialogue_{dlg_id}",
                    split_hint=split_hint,
                    text=text,
                )
            )
    return samples


def load_goemotions_tsv_samples(tsv_path: Path, label_names: list[str], split_hint: str = "train") -> list[DataSample]:
    """Load GoEmotions TSV (``text\\tcomma_separated_label_ids\\tid``) mapped to Ekman 7 classes."""
    samples: list[DataSample] = []
    if not tsv_path.exists():
        return samples

    with tsv_path.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            if not text:
                continue
            raw_ids = [token.strip() for token in parts[1].split(",") if token.strip()]
            mapped = None
            for raw_id in raw_ids:
                if raw_id.isdigit():
                    pos = int(raw_id)
                    if 0 <= pos < len(label_names):
                        mapped = map_dataset_label("goemotions", label_names[pos])
                        if mapped is not None:
                            break
            if mapped is None:
                continue
            uid = parts[2].strip() if len(parts) > 2 else str(idx)
            samples.append(
                DataSample(
                    sample_id=f"goemotions_{split_hint}_{uid}",
                    dataset="goemotions",
                    emotion=mapped,
                    label_idx=LABEL_TO_IDX[mapped],
                    group_id=f"goemotions_{uid}",
                    split_hint=split_hint,
                    text=text,
                )
            )
    return samples
