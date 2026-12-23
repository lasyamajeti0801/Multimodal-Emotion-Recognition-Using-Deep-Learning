"""Tests for facial CLAHE ablation and statistical significance runner."""

from __future__ import annotations

from pathlib import Path

from experiments.run_facial_ablation import run_facial_preprocessing_ablation
from research.run_statistical_evaluation import run_statistical_significance_evaluation


def test_facial_ablation_and_stats_runners(tmp_path: Path) -> None:
    fac_out = tmp_path / "facial_ablation.json"
    fac_res = run_facial_preprocessing_ablation(output_path=fac_out, samples_per_class=8, epochs=2)
    assert fac_out.exists()
    assert set(fac_res["variants"].keys()) == {"raw_grayscale", "clahe_normalized"}

    stat_out = tmp_path / "stats.json"
    stat_res = run_statistical_significance_evaluation(output_path=stat_out)
    assert stat_out.exists()
    assert stat_res["test_samples"] == 68
    assert "fusion_vs_text" in stat_res["mcnemar_tests"]
