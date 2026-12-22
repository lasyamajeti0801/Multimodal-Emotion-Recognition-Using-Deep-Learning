"""Unit tests for statistical significance calculations and matplotlib figure generation."""

from __future__ import annotations

from pathlib import Path

from research.generate_plots import generate_benchmark_figures
from research.statistical_tests import exact_mcnemar_test, paired_bootstrap_accuracy_ci


def test_bootstrap_ci_and_mcnemar() -> None:
    y_true = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4]
    pred_good = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4]
    pred_weak = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    ci = paired_bootstrap_accuracy_ci(y_true, pred_good, n_bootstrap=200, seed=42)
    assert ci.point_estimate == 1.0
    assert ci.ci_low_95 <= ci.point_estimate <= ci.ci_high_95

    mc = exact_mcnemar_test(y_true, pred_good, pred_weak)
    assert mc["a_only_correct"] == 9
    assert mc["b_only_correct"] == 0
    assert mc["significant_at_0_05"] is True


def test_generate_benchmark_figures(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bench_json = root / "experiments" / "results" / "benchmark_summary.json"
    if not bench_json.exists():
        return
    figs = generate_benchmark_figures(benchmark_json=bench_json, output_dir=tmp_path)
    assert len(figs) == 3
    assert all(p.exists() and p.stat().st_size > 1000 for p in figs)
