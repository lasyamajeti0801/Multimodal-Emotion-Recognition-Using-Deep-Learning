"""Tests for confusion-matrix error analysis extraction and markdown generation."""

from __future__ import annotations

from pathlib import Path

from research.error_analysis import extract_top_confusions, generate_error_analysis_report


def test_extract_top_confusions_ordering() -> None:
    cm = [[0] * 7 for _ in range(7)]
    cm[0][4] = 12
    cm[5][3] = 5
    cm[2][2] = 20  # diagonal must be ignored
    top = extract_top_confusions(cm, top_k=2)
    assert len(top) == 2
    assert top[0] == {"true_emotion": "angry", "predicted_emotion": "neutral", "count": 12}
    assert top[1] == {"true_emotion": "sad", "predicted_emotion": "happy", "count": 5}


def test_generate_error_analysis_report(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bench = root / "experiments" / "results" / "benchmark_summary.json"
    out_md = tmp_path / "ERROR_ANALYSIS.md"
    content = generate_error_analysis_report(benchmark_json=bench, output_md=out_md)
    assert out_md.exists()
    assert "GoEmotions" in content
    assert "Top Confusion Pairs" in content
