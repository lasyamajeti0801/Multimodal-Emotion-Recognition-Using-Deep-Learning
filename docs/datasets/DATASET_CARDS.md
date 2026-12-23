# Dataset Cards & Governance

## 1. FER-2013
- **Modality:** Facial (`48x48` grayscale)
- **Canonical Classes:** 7 (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`)
- **License:** Competition / Academic Research Use
- **Local Directory:** `datasets/raw/fer2013/`
- **Leakage Controls:** Predefined split boundaries + `deduplicate_samples` SHA-256 hashing.

## 2. RAVDESS
- **Modality:** Speech + Audio-Visual (`48 kHz` WAV -> resampled to `16 kHz`)
- **Mapping:** `01,02->neutral`, `03->happy`, `04->sad`, `05->angry`, `06->fear`, `07->disgust`, `08->surprise`
- **License:** CC BY-NA-SC 4.0
- **Leakage Controls:** Actor-disjoint splitting grouped by `Actor_01..Actor_24`.

## 3. CREMA-D
- **Modality:** Speech + Audio-Visual (`16 kHz` WAV)
- **Mapping:** `ANG->angry`, `DIS->disgust`, `FEA->fear`, `HAP->happy`, `NEU->neutral`, `SAD->sad`
- **License:** ODbL v1.0
- **Leakage Controls:** Speaker-disjoint splitting across 91 actor IDs.

## 4. MELD
- **Modality:** Text + Audio + Video (Conversational multi-party TV dialogues)
- **Mapping:** `anger->angry`, `disgust->disgust`, `fear->fear`, `joy->happy`, `neutral->neutral`, `sadness->sad`, `surprise->surprise`
- **License:** GPL-3.0
- **Leakage Controls:** Official `train / dev / test` dialogue-disjoint splits grouped by `Dialogue_ID`.

## 5. GoEmotions
- **Modality:** Text (28 fine-grained labels mapped to 7 Ekman classes)
- **License:** Apache-2.0
- **Leakage Controls:** Official `train / dev / test` splits + normalized text deduplication.
