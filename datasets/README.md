# Datasets Documentation

## Supported Public Datasets

| Dataset | Modalities | License | Notes |
|---|---|---|---|
| **FER-2013** | Facial (48x48 grayscale) | Academic / ICML 2013 | 7 Ekman classes (`0..6`). Place under `datasets/raw/fer2013/`. |
| **RAVDESS** | Speech + Audio-Visual | CC BY-NA-SC 4.0 | 24 actors, 8 emotions (`calm` folded to `neutral`). Place under `datasets/raw/ravdess/`. |
| **CREMA-D** | Speech + Audio-Visual | ODbL v1.0 | 91 actors, 6 emotions (`ANG, DIS, FEA, HAP, NEU, SAD`). Place under `datasets/raw/cremad/`. |
| **MELD** | Facial + Speech + Text | GPL-3.0 | Multi-party Friends dialogues grouped by `Dialogue_ID`. Place under `datasets/raw/meld/`. |
| **GoEmotions** | Text (28 labels -> 7 Ekman) | Apache-2.0 | Official Google Research Ekman taxonomy mapping. Place under `datasets/raw/goemotions/`. |

## Leakage Prevention
All dataset splits use `datasets.splits.leakage_free_split`, grouping samples by speaker/actor/dialogue identifier (`group_id`) so the same speaker or dialogue never appears in both training and evaluation splits. Prior to splitting, `datasets.deduplication.deduplicate_samples` removes duplicate normalized text utterances and identical media files via SHA-256 content hashing.
