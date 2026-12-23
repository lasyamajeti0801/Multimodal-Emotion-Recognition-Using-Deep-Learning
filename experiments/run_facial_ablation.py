"""Facial Preprocessing Ablation: CLAHE-normalized vs Raw grayscale input."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from experiments.controlled_benchmark import generate_controlled_multimodal_dataset
from ml.common.config import get_ml_config
from ml.common.seed import set_global_seed
from ml.training.train_unimodal import train_facial_model


def _apply_clahe_batch(x_face: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = np.empty_like(x_face)
    for i in range(len(x_face)):
        u8 = np.clip(x_face[i, 0] * 255.0, 0.0, 255.0).astype(np.uint8)
        eq = clahe.apply(u8).astype(np.float32) / 255.0
        out[i, 0] = eq
    return out


def run_facial_preprocessing_ablation(
    output_path: Path | None = None,
    samples_per_class: int = 24,
    epochs: int = 10,
) -> dict[str, Any]:
    """Compare raw grayscale vs CLAHE-equalized facial input on FacialSEResNet."""
    cfg = get_ml_config()
    set_global_seed(cfg.seed)
    out_file = output_path or (cfg.experiments_results_dir / "facial_ablation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    data = generate_controlled_multimodal_dataset(samples_per_class=samples_per_class, seed=cfg.seed)
    n = len(data.y)
    n_tr = int(0.65 * n)
    n_va = int(0.15 * n)

    variants = {
        "raw_grayscale": data.x_face,
        "clahe_normalized": _apply_clahe_batch(data.x_face),
    }

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        for name, x_arr in variants.items():
            res, _, _ = train_facial_model(
                x_arr[:n_tr], data.y[:n_tr],
                x_arr[n_tr : n_tr + n_va], data.y[n_tr : n_tr + n_va],
                x_arr[n_tr + n_va :], data.y[n_tr + n_va :],
                checkpoint_path=Path(tmp_dir) / f"facial_{name}.pt",
                dataset_name=f"Facial Ablation ({name})",
                epochs=epochs,
                seed=cfg.seed,
            )
            results[name] = {
                "accuracy": res.test_metrics["accuracy"],
                "macro_f1": res.test_metrics["macro_f1"],
                "roc_auc_macro": res.test_metrics["roc_auc_macro"],
                "ece": res.test_metrics["ece"],
                "train_seconds": res.train_seconds,
            }

    payload = {
        "total_samples": n,
        "test_samples": n - n_tr - n_va,
        "epochs": epochs,
        "variants": results,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_facial_preprocessing_ablation(), indent=2))
