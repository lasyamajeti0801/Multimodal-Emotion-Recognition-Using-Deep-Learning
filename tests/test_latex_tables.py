"""Unit tests for IEEE LaTeX benchmark table serialization."""

from __future__ import annotations

from pathlib import Path

from research.latex_tables import export_latex_from_summary


def test_export_latex_from_real_benchmark_summary(tmp_path: Path) -> None:
    summary = Path("experiments/results/benchmark_summary.json")
    assert summary.exists()
    out = export_latex_from_summary(summary, tmp_path / "benchmarks.tex")
    content = out.read_text(encoding="utf-8")
    assert "begin{tabular}" in content
    assert "GatedAttentionFusionNet" in content or "FacialSEResNet" in content
    assert "end{tabular}" in content
