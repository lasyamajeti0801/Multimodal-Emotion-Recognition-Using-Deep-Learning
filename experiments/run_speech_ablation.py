"""Reproducible Speech Representation Ablation: MFCC-only vs MFCC+Mel vs Full 115-ch."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from experiments.controlled_benchmark import generate_controlled_multimodal_dataset
from experiments.speech_feature_ablation import get_speech_feature_slices, slice_acoustic_features
from ml.common.config import get_ml_config
from ml.common.seed import set_global_seed
from ml.training.train_unimodal import train_speech_model


def run_speech_channel_ablation(
    output_path: Path | None = None,
    samples_per_class: int = 24,
    epochs: int = 10,
) -> dict[str, Any]:
    """Benchmark MFCC-only (40), MFCC+Mel (104), and Full 115-ch acoustic tensors."""
    cfg = get_ml_config()
    set_global_seed(cfg.seed)
    out_file = output_path or (cfg.experiments_results_dir / "speech_ablation.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    data = generate_controlled_multimodal_dataset(samples_per_class=samples_per_class, seed=cfg.seed)
    n = len(data.y)
    n_tr = int(0.65 * n)
    n_va = int(0.15 * n)

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_ckpt_dir = Path(tmp_dir)
        for spec in get_speech_feature_slices():
            x_sliced = slice_acoustic_features(data.x_speech, spec.name)
            res, _, _ = train_speech_model(
                x_sliced[:n_tr], data.y[:n_tr],
                x_sliced[n_tr : n_tr + n_va], data.y[n_tr : n_tr + n_va],
                x_sliced[n_tr + n_va :], data.y[n_tr + n_va :],
                checkpoint_path=tmp_ckpt_dir / f"speech_{spec.name}.pt",
                dataset_name=f"Speech Ablation ({spec.name})",
                epochs=epochs,
                seed=cfg.seed,
            )
            results[spec.name] = {
                "channels": int(x_sliced.shape[1]),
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
        "representations": results,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = run_speech_channel_ablation()
    print(json.dumps(summary, indent=2))
