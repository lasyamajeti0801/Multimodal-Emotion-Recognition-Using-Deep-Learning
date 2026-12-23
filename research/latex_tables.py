"""Generate IEEE-formatted LaTeX tables directly from real benchmark JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def escape_latex(text: str) -> str:
    """Escape common LaTeX special characters in model names."""
    return text.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def generate_benchmark_latex_table(benchmark_data: dict[str, Any]) -> str:
    """Build a LaTeX tabular snippet comparing unimodal and multimodal models."""
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Model & Accuracy & Macro-F1 & ROC-AUC & ECE \\\\",
        "\\hline",
    ]
    models = benchmark_data.get("controlled_multimodal_split", {}).get("models", {})
    for key, entry in models.items():
        display = str(entry.get("model_name", key))
        metrics = entry.get("metrics", {})
        acc = float(metrics.get("accuracy", 0.0)) * 100.0
        f1 = float(metrics.get("macro_f1", 0.0)) * 100.0
        auc = metrics.get("roc_auc_macro")
        ece = float(metrics.get("ece", 0.0))
        auc_str = f"{float(auc):.3f}" if auc is not None else "--"
        lines.append(
            f"{escape_latex(display)} & {acc:.2f}\\% & {f1:.2f}\\% & {auc_str} & {ece:.4f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(lines)


def export_latex_from_summary(summary_json: Path, output_tex: Path) -> Path:
    """Load real JSON metrics and write a standalone LaTeX table artifact."""
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    latex = generate_benchmark_latex_table(data)
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    output_tex.write_text(latex, encoding="utf-8")
    return output_tex
