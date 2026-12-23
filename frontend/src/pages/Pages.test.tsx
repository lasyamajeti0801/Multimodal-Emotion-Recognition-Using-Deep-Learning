import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AnalyticsPage } from "../pages/AnalyticsPage";
import { ComparisonAndResearchPage } from "../pages/ComparisonAndResearchPage";
import { HistoryPage } from "../pages/HistoryPage";
import { MultimodalPage } from "../pages/MultimodalPage";
import type { BenchmarkResponse } from "../types/emotion";

const SAMPLE_BENCHMARKS: BenchmarkResponse = {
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
          per_class: {
            happy: { precision: 1.0, recall: 1.0, f1: 1.0, support: 10, roc_auc: 1.0 },
          },
          confusion_matrix: Array.from({ length: 7 }, (_, i) =>
            Array.from({ length: 7 }, (_, j) => (i === j ? 10 : 0))
          ),
          roc_curves: { happy: { fpr: [0, 1], tpr: [0, 1], auc: [1.0] } },
          support_total: 68,
        },
      },
    },
    missing_modality_ablation: {
      "All Modalities (V+A+T)": {
        accuracy: 1.0,
        macro_f1: 1.0,
        roc_auc_macro: 1.0,
        ece: 0.0167,
        mean_modality_weights: { facial: 0.4485, speech: 0.3667, text: 0.1848 },
      },
    },
    confidence_rejection_curve: [
      { threshold: 0.0, coverage: 1.0, selective_accuracy: 1.0, retained_samples: 68 },
    ],
  },
  public_dataset_benchmarks: {},
};

describe("Research Dashboard Pages", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders AnalyticsPage and ComparisonAndResearchPage with benchmark metrics", () => {
    render(
      <div>
        <AnalyticsPage benchmarks={SAMPLE_BENCHMARKS} loading={false} />
        <ComparisonAndResearchPage
          mode="comparison"
          benchmarks={SAMPLE_BENCHMARKS}
          datasets={[]}
          loading={false}
        />
      </div>
    );

    expect(screen.getByText(/Confusion Matrix/i)).toBeInTheDocument();
    expect(screen.getByText(/Missing-Modality Robustness Ablation/i)).toBeInTheDocument();
    expect(screen.getByText("All Modalities (V+A+T)")).toBeInTheDocument();
  });

  it("runs MultimodalPage text-only fallback inference and renders HistoryPage items", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/predict/multimodal")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              modality: "multimodal",
              emotion: "happy",
              confidence: 0.89,
              probabilities: {
                angry: 0.01,
                disgust: 0.01,
                fear: 0.01,
                happy: 0.89,
                neutral: 0.04,
                sad: 0.02,
                surprise: 0.02,
              },
              active_modalities: ["text"],
              missing_modalities: ["facial", "speech"],
              fusion_strategy: "gated_attention",
              modality_weights: { facial: 0, speech: 0, text: 1 },
              cross_modal_attention: [[0, 0, 1]],
              uncertainty_entropy: 0.21,
              confidence_tier: "high",
              explanation_summary: "Predicted 'happy' via gated_attention using text.",
              strategy_comparison: {
                gated_attention: { emotion: "happy", confidence: 0.89, probabilities: {} },
              },
              unimodal_outputs: {},
              checkpoint_loaded: true,
              latency_ms: 8.2,
            }),
            { status: 200 }
          )
        );
      }
      if (url.includes("/history")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              total: 1,
              items: [
                {
                  id: 1,
                  created_at: new Date().toISOString(),
                  modality: "multimodal",
                  fusion_strategy: "gated_attention",
                  predicted_emotion: "happy",
                  confidence: 0.89,
                  uncertainty_entropy: 0.21,
                  confidence_tier: "high",
                  probabilities: {},
                  active_modalities: ["text"],
                  modality_weights: { text: 1 },
                  xai_summary: null,
                  input_summary: "txt:delighted",
                  latency_ms: 8.2,
                  source_type: "multimodal_studio",
                },
              ],
            }),
            { status: 200 }
          )
        );
      }
      if (url.includes("/analytics/experiments")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              total: 1,
              runs: [
                {
                  id: 1,
                  created_at: new Date().toISOString(),
                  run_name: "controlled_fusion_gated_attention",
                  dataset_name: "Controlled Multimodal Split",
                  model_name: "Gated Cross-Modal Attention Fusion",
                  accuracy: 1.0,
                  macro_f1: 1.0,
                  roc_auc: 1.0,
                  ece: 0.0167,
                },
              ],
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <div>
        <MultimodalPage onDataMutated={() => {}} />
        <HistoryPage onDataMutated={() => {}} />
        <ComparisonAndResearchPage
          mode="research"
          benchmarks={SAMPLE_BENCHMARKS}
          datasets={[]}
          loading={false}
        />
      </div>
    );

    const textarea = screen.getByPlaceholderText(/Enter accompanying transcript/i);
    fireEvent.change(textarea, { target: { value: "I am delighted with these results!" } });
    fireEvent.click(screen.getByRole("button", { name: /Run Multimodal Fusion Inference/i }));

    await waitFor(() => {
      expect(screen.getByText(/Predicted 'happy' via gated_attention/i)).toBeInTheDocument();
      expect(screen.getByText("txt:delighted")).toBeInTheDocument();
      expect(screen.getByText("controlled_fusion_gated_attention")).toBeInTheDocument();
    });
  });
});
