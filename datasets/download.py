"""Public dataset acquisition utilities for GoEmotions and MELD text splits."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from ml.common.config import get_ml_config

GOEMOTIONS_URLS = {
    "emotions.txt": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/emotions.txt",
    "train.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/train.tsv",
    "dev.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/dev.tsv",
    "test.tsv": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/test.tsv",
}

MELD_URLS = {
    "train_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
    "dev_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
    "test_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
}


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "MER-Research-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())
    return dest


def download_goemotions(raw_root: Path | None = None) -> Path:
    """Download official GoEmotions TSV splits and emotion label list (Apache-2.0)."""
    base = (raw_root or get_ml_config().datasets_raw_dir) / "goemotions"
    for filename, url in GOEMOTIONS_URLS.items():
        _download_file(url, base / filename)
    return base


def download_meld_text(raw_root: Path | None = None) -> Path:
    """Download official MELD train/dev/test utterance CSVs (GPL-3.0)."""
    base = (raw_root or get_ml_config().datasets_raw_dir) / "meld"
    for filename, url in MELD_URLS.items():
        _download_file(url, base / filename)
    return base


if __name__ == "__main__":
    g_dir = download_goemotions()
    m_dir = download_meld_text()
    print(f"Downloaded GoEmotions to {g_dir}")
    print(f"Downloaded MELD CSVs to {m_dir}")
