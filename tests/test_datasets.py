"""Unit tests for dataset loaders, leakage-free splitting, validation, and augmentations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from datasets.augmentation import augment_audio_waveform, augment_face_image, augment_text_tokens
from datasets.loaders import (
    DataSample,
    load_cremad_audio_samples,
    load_goemotions_tsv_samples,
    load_meld_csv_samples,
    load_ravdess_audio_samples,
)
from datasets.registry import get_dataset_status
from datasets.splits import leakage_free_split
from datasets.validation import compute_class_weights, validate_samples


def test_dataset_registry_reports_all_five() -> None:
    statuses = get_dataset_status(Path("nonexistent_dir_xyz"))
    keys = {item["key"] for item in statuses}
    assert keys == {"fer2013", "ravdess", "cremad", "meld", "goemotions"}
    assert all(item["is_present_locally"] is False for item in statuses)


def test_ravdess_and_cremad_filename_loaders(tmp_path: Path) -> None:
    rav_dir = tmp_path / "ravdess" / "Actor_01"
    rav_dir.mkdir(parents=True)
    (rav_dir / "03-01-05-01-01-01-01.wav").write_bytes(b"RIFF")
    (rav_dir / "03-01-03-01-01-01-02.wav").write_bytes(b"RIFF")

    rav_samples = load_ravdess_audio_samples(tmp_path / "ravdess")
    assert len(rav_samples) == 2
    assert {s.emotion for s in rav_samples} == {"angry", "happy"}
    assert rav_samples[0].group_id != rav_samples[1].group_id

    crema_dir = tmp_path / "cremad"
    crema_dir.mkdir()
    (crema_dir / "1001_DFA_SAD_XX.wav").write_bytes(b"RIFF")
    crema_samples = load_cremad_audio_samples(crema_dir)
    assert len(crema_samples) == 1
    assert crema_samples[0].emotion == "sad"
    assert crema_samples[0].group_id == "cremad_actor_1001"


def test_meld_and_goemotions_loaders(tmp_path: Path) -> None:
    meld_csv = tmp_path / "meld.csv"
    meld_csv.write_text(
        "Utterance,Emotion,Dialogue_ID,Utterance_ID\n"
        '"I am so thrilled today!",joy,10,0\n'
        '"This is terrible.",anger,11,0\n',
        encoding="utf-8",
    )
    meld_samples = load_meld_csv_samples(meld_csv, split_hint="dev")
    assert len(meld_samples) == 2
    assert meld_samples[0].emotion == "happy"
    assert meld_samples[1].emotion == "angry"

    go_tsv = tmp_path / "goemotions.tsv"
    go_tsv.write_text("Thank you so much!\t1\tg1\nI feel awful\t2\tg2\n", encoding="utf-8")
    labels = ["neutral", "gratitude", "sadness"]
    go_samples = load_goemotions_tsv_samples(go_tsv, labels)
    assert len(go_samples) == 2
    assert go_samples[0].emotion == "happy"
    assert go_samples[1].emotion == "sad"


def test_leakage_free_split_and_validation() -> None:
    samples = [
        DataSample(
            sample_id=f"s_{i}",
            dataset="ravdess",
            emotion="happy" if i % 2 == 0 else "sad",
            label_idx=3 if i % 2 == 0 else 5,
            group_id=f"actor_{i // 3}",
            text="hello world",
        )
        for i in range(30)
    ]
    bundle = leakage_free_split(samples, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert bundle.verify_no_leakage()
    assert len(bundle.train) + len(bundle.val) + len(bundle.test) == 30

    report = validate_samples(samples, check_files_exist=False)
    assert report.valid_samples == 30
    assert report.duplicate_ids == 0

    weights = compute_class_weights([s.label_idx for s in samples])
    assert weights.shape == (7,)
    assert np.all(weights > 0)


def test_augmentations_preserve_shapes() -> None:
    rng = np.random.default_rng(7)
    img = np.full((48, 48), 120, dtype=np.uint8)
    aug_img = augment_face_image(img, rng)
    assert aug_img.shape == (48, 48)

    wav = np.sin(np.linspace(0, 20, 16000)).astype(np.float32)
    aug_wav = augment_audio_waveform(wav, rng, sample_rate=16000)
    assert aug_wav.shape == wav.shape
    assert np.max(np.abs(aug_wav)) <= 1.0

    aug_txt = augment_text_tokens("I am genuinely happy about this great result", rng)
    assert len(aug_txt.split()) >= 2
