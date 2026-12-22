"""Automated confusion-matrix and per-class error analysis from real benchmark JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.common.taxonomy import EMOTION_LABELS


def extract_top_confusions(cm: list[list[int]], top_k: int = 5) -> list[dict[str, Any]]:
    """Return top off-diagonal (true -> predicted) error pairs sorted by count."""
    pairs: list[dict[str, Any]] = []
    for r_idx, row in enumerate(cm):
        for c_idx, count in enumerate(row):
            if r_idx != c_idx and count > 0:
                pairs.append(
                    {
                        "true_emotion": EMOTION_LABELS[r_idx],
                        "predicted_emotion": EMOTION_LABELS[c_idx],
                        "count": int(count),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def generate_error_analysis_report(
    benchmark_json: Path | None = None,
    output_md: Path | None = None,
) -> str:
    """Generate markdown error analysis strictly from exported benchmark_summary.json."""
    root = Path(__file__).resolve().parents[1]
    src = benchmark_json or (root / "experiments" / "results" / "benchmark_summary.json")
    dst = output_md or (root / "docs" / "research" / "ERROR_ANALYSIS.md")

    data = json.loads(src.read_text(encoding="utf-8"))
    lines: list[str] = [
        "# Quantitative Error & Confusion Matrix Analysis",
        "",
        "Generated automatically from [`experiments/results/benchmark_summary.json`](../../experiments/results/benchmark_summary.json).",
        "",
    ]

    sections: list[tuple[str, dict[str, Any]]] = []
    cm_split = data.get("controlled_multimodal_split", {})
    for key, val in cm_split.get("models", {}).items():
        sections.append((f"Controlled Split — {val['model_name']} (`{key}`)", val["metrics"]))

    for key, val in data.get("public_dataset_benchmarks", {}).items():
        if isinstance(val, dict) and "metrics" in val:
            sections.append((f"Public Benchmark — {val['dataset_name']} (`{key}`)", val["metrics"]))

    for title, metrics in sections:
        lines.append(f"## {title}")
        lines.append(
            f"- **Accuracy:** `{metrics['accuracy']:.4f}` | **Macro F1:** `{metrics['macro_f1']:.4f}` | **ECE:** `{metrics['ece']:.4f}`"
        )
        per_cls = metrics.get("per_class", {})
        if per_cls:
            ranked = sorted(per_cls.items(), key=lambda kv: kv[1]["f1"])
            worst_lbl, worst_val = ranked[0]
            best_lbl, best_val = ranked[-1]
            lines.append(
                f"- **Strongest Class:** `{best_lbl}` (F1 `{best_val['f1']:.4f}`, support `{best_val['support']}`)"
            )
            lines.append(
                f"- **Weakest Class:** `{worst_lbl}` (F1 `{worst_val['f1']:.4f}`, support `{worst_val['support']}`)"
            )
        confs = extract_top_confusions(metrics.get("confusion_matrix", []))
        if confs:
            conf_str = ", ".join(
                f"`{c['true_emotion']} -> {c['predicted_emotion']}` ({c['count']})" for c in confs
            )
            lines.append(f"- **Top Confusion Pairs:** {conf_str}")
        else:
            lines.append("- **Top Confusion Pairs:** None (0 misclassifications on this split).")
        lines.append("")

    content = "\n".join(lines)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content, encoding="utf-8")
    return content


if __name__ == "__main__":
    generate_error_analysis_report()
    print("Generated docs/research/ERROR_ANALYSIS.md")
