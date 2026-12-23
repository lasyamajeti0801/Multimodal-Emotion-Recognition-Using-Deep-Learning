import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { BenchmarkResponse } from "../types/emotion";
import { AnalyticsPage } from "./AnalyticsPage";

const BENCH: BenchmarkResponse = {
  available: true,
  controlled_multimodal_split: {
    dataset_name: "Controlled Multimodal Split",
    total_samples: 336,
    train_samples: 218,
    val_samples: 50,
    test_samples: 68,
    models: {
      fusion_gated_attention: {
        model_name: "Gated Cross-Modal Attention Fusion",
        metrics: {
          accuracy: 1.0,
          macro_precision: 1.0,
          macro_recall: 1.0,
          macro_f1: 1.0,
          weighted_f1: 1.0,
          ece: 0.0167,
          brier_score: 0.0011,
          roc_auc_macro: 1.0,
          per_class: { happy: { precision: 1, recall: 1, f1: 1, support: 10, roc_auc: 1 } },
          confusion_matrix: Array.from({ length: 7 }, (_, i) =>
            Array.from({ length: 7 }, (_, j) => (i === j ? 10 : 0))
          ),
          roc_curves: { happy: { fpr: [0, 1], tpr: [0, 1], auc: [1.0] } },
          support_total: 68,
        },
      },
      facial_se_resnet_pytorch: {
        model_name: "FacialSEResNet (PyTorch)",
        metrics: {
          accuracy: 0.9559,
          macro_precision: 0.961,
          macro_recall: 0.9571,
          macro_f1: 0.9522,
          weighted_f1: 0.952,
          ece: 0.0462,
          brier_score: 0.0345,
          roc_auc_macro: 1.0,
          per_class: { happy: { precision: 0.95, recall: 0.95, f1: 0.95, support: 10, roc_auc: 1 } },
          confusion_matrix: Array.from({ length: 7 }, (_, i) =>
            Array.from({ length: 7 }, (_, j) => (i === j ? 9 : 0))
          ),
          roc_curves: { happy: { fpr: [0, 1], tpr: [0, 1], auc: [1.0] } },
          support_total: 68,
        },
      },
    },
    missing_modality_ablation: {},
    confidence_rejection_curve: [],
  },
};

describe("AnalyticsPage interactions", () => {
  it("switches inspected model metrics via dropdown selector", () => {
    render(<AnalyticsPage benchmarks={BENCH} loading={false} />);
    expect(screen.getByText(/Detailed breakdown for Gated Cross-Modal Attention Fusion/i)).toBeInTheDocument();

    const select = screen.getByRole("combobox");
    fireEvent.change(select, { target: { value: "facial_se_resnet_pytorch" } });
    expect(screen.getByText(/Detailed breakdown for FacialSEResNet \(PyTorch\)/i)).toBeInTheDocument();
    expect(screen.getByText("95.6%")).toBeInTheDocument();
  });
});
