"""Generate publication-ready matplotlib figures directly from benchmark_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_benchmark_figures(
    benchmark_json: Path | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Render real benchmark comparison, missing-modality ablation, and risk-coverage figures."""
    root = Path(__file__).resolve().parents[1]
    src = benchmark_json or (root / "experiments" / "results" / "benchmark_summary.json")
    out = output_dir or (root / "research" / "figures")
    out.mkdir(parents=True, exist_ok=True)

    data = json.loads(src.read_text(encoding="utf-8"))
    cm = data["controlled_multimodal_split"]
    created: list[Path] = []

    # 1. Model Accuracy & Calibration ECE Comparison
    models = cm["models"]
    names = [m["model_name"].replace(" (PyTorch)", "") for m in models.values()]
    accs = [m["metrics"]["accuracy"] * 100.0 for m in models.values()]
    f1s = [m["metrics"]["macro_f1"] * 100.0 for m in models.values()]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#0ea5e9")
    ax.bar(x + w / 2, f1s, w, label="Macro F1 (%)", color="#8b5cf6")
    ax.set_ylabel("Score (%)")
    ax.set_title("Unimodal vs. Multimodal Fusion Performance (Held-Out Test Split)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    p1 = out / "model_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    created.append(p1)

    # 2. Missing-Modality Robustness Ablation
    ablation = cm["missing_modality_ablation"]
    sub_names = list(ablation.keys())
    sub_accs = [v["accuracy"] * 100.0 for v in ablation.values()]
    sub_eces = [v["ece"] for v in ablation.values()]

    fig, ax1 = plt.subplots(figsize=(9.2, 4.6))
    ax1.bar(sub_names, sub_accs, color="#10b981", alpha=0.85, label="Accuracy (%)")
    ax1.set_ylabel("Accuracy (%)", color="#047857")
    ax1.set_ylim(0, 108)
    ax1.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax2 = ax1.twinx()
    ax2.plot(sub_names, sub_eces, color="#ef4444", marker="o", linewidth=2, label="ECE (lower=better)")
    ax2.set_ylabel("Expected Calibration Error (ECE)", color="#b91c1c")
    ax1.set_title("Missing-Modality Robustness Across All 7 Active Subsets")
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p2 = out / "missing_modality_ablation.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    created.append(p2)

    # 3. Confidence-Based Risk-Coverage Curve
    curve = cm["confidence_rejection_curve"]
    thrs = [c["threshold"] for c in curve]
    covs = [c["coverage"] * 100.0 for c in curve]
    sels = [c["selective_accuracy"] * 100.0 for c in curve]

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.plot(thrs, sels, marker="s", color="#0ea5e9", linewidth=2, label="Selective Accuracy (%)")
    ax.plot(thrs, covs, marker="^", color="#f59e0b", linewidth=2, label="Retained Coverage (%)")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Confidence-Based Selective Prediction (Risk-Coverage)")
    ax.set_ylim(0, 108)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    p3 = out / "risk_coverage_curve.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    created.append(p3)

    return created


if __name__ == "__main__":
    paths = generate_benchmark_figures()
    for p in paths:
        print("Generated:", p)
