"""Public dataset registry, license terms, and local availability inspection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata describing a supported public emotion dataset."""

    key: str
    name: str
    modalities: tuple[str, ...]
    license_info: str
    source_url: str
    raw_subdir: str
    expected_classes: int
    citation_note: str
    splitting_strategy: str


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "fer2013": DatasetSpec(
        key="fer2013",
        name="FER-2013 (Facial Expression Recognition 2013)",
        modalities=("facial",),
        license_info="Competition / Academic Research Use (ICML 2013 Workshop)",
        source_url="https://www.kaggle.com/datasets/msambare/fer2013",
        raw_subdir="fer2013",
        expected_classes=7,
        citation_note="Goodfellow et al., ICML Workshop on Representation Learning, 2013.",
        splitting_strategy="Predefined Training / PublicTest / PrivateTest splits + perceptual hash deduplication.",
    ),
    "ravdess": DatasetSpec(
        key="ravdess",
        name="RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)",
        modalities=("speech", "facial"),
        license_info="CC BY-NA-SC 4.0 (Non-Commercial Academic Use)",
        source_url="https://zenodo.org/record/1188976",
        raw_subdir="ravdess",
        expected_classes=8,
        citation_note="Livingstone & Russo, PLOS ONE 13(5): e0196391, 2018.",
        splitting_strategy="Speaker-independent StratifiedGroupKFold grouped by Actor_01..Actor_24.",
    ),
    "cremad": DatasetSpec(
        key="cremad",
        name="CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)",
        modalities=("speech", "facial"),
        license_info="Open Database License (ODbL) v1.0",
        source_url="https://github.com/CheyneyComputerScience/CREMA-D",
        raw_subdir="cremad",
        expected_classes=6,
        citation_note="Cao et al., IEEE Transactions on Affective Computing, 2014.",
        splitting_strategy="Actor-independent grouped split by 91 unique speaker IDs.",
    ),
    "meld": DatasetSpec(
        key="meld",
        name="MELD (Multimodal EmotionLines Dataset)",
        modalities=("facial", "speech", "text"),
        license_info="GPL-3.0 (Academic & Research)",
        source_url="https://affective-meld.github.io/",
        raw_subdir="meld",
        expected_classes=7,
        citation_note="Poria et al., ACL 2019.",
        splitting_strategy="Official train/dev/test dialogue-disjoint splits grouped by Dialogue_ID.",
    ),
    "goemotions": DatasetSpec(
        key="goemotions",
        name="GoEmotions (Google Fine-Grained Emotion Dataset)",
        modalities=("text",),
        license_info="Apache-2.0",
        source_url="https://huggingface.co/datasets/google-research-datasets/go_emotions",
        raw_subdir="goemotions",
        expected_classes=28,
        citation_note="Demszky et al., ACL 2020 (mapped via official Ekman 7-class taxonomy).",
        splitting_strategy="Official train/dev/test split with text deduplication.",
    ),
}


def get_dataset_status(raw_root: Path | None = None) -> list[dict[str, Any]]:
    """Inspect local availability of registered public datasets without fabricating counts."""
    base = raw_root or (Path(__file__).resolve().parent / "raw")
    statuses: list[dict[str, Any]] = []
    for _key, spec in DATASET_REGISTRY.items():
        path = base / spec.raw_subdir
        exists = path.exists() and any(path.iterdir()) if path.exists() else False
        file_count = sum(1 for p in path.rglob("*") if p.is_file()) if exists else 0
        item = asdict(spec)
        item["local_path"] = str(path)
        item["is_present_locally"] = exists
        item["local_file_count"] = file_count
        statuses.append(item)
    return statuses
