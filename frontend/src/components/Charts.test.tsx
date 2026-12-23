import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ConfusionMatrixChart } from "./ConfusionMatrixChart";
import { CrossModalAttentionMatrix } from "./CrossModalAttentionMatrix";
import { MelHeatmap } from "./MelHeatmap";
import { ProbabilityChart } from "./ProbabilityChart";
import { RocCurveChart } from "./RocCurveChart";
import { EmotionBadge, EmptyState, ErrorBanner, StatCard } from "./ui";

describe("Visualization & UI Components", () => {
  it("renders StatCard, EmotionBadge, EmptyState, and ErrorBanner", () => {
    render(
      <div>
        <StatCard label="Macro F1" value="95.2%" sub="Held-out test" />
        <EmotionBadge emotion="happy" confidence={0.875} />
        <EmptyState title="No items" description="Upload a sample." />
        <ErrorBanner message="Invalid audio stream" />
      </div>
    );

    expect(screen.getByText("Macro F1")).toBeInTheDocument();
    expect(screen.getByText("95.2%")).toBeInTheDocument();
    expect(screen.getByText("87.5%")).toBeInTheDocument();
    expect(screen.getByText("No items")).toBeInTheDocument();
    expect(screen.getByText("Invalid audio stream")).toBeInTheDocument();
  });

  it("renders ConfusionMatrixChart, ProbabilityChart, RocCurveChart, and MelHeatmap", () => {
    const matrix = Array.from({ length: 7 }, (_, i) =>
      Array.from({ length: 7 }, (_, j) => (i === j ? 10 : 0))
    );
    const mel = Array.from({ length: 4 }, () => [0.1, 0.5, 0.9]);
    const wave = [0.1, 0.4, 0.8, 0.3];

    render(
      <div>
        <ConfusionMatrixChart matrix={matrix} />
        <ProbabilityChart
          probabilities={{
            angry: 0.05,
            disgust: 0.05,
            fear: 0.05,
            happy: 0.7,
            neutral: 0.05,
            sad: 0.05,
            surprise: 0.05,
          }}
        />
        <RocCurveChart
          rocCurves={{
            happy: { fpr: [0, 0.5, 1], tpr: [0, 0.9, 1], auc: [0.95] },
          }}
        />
        <MelHeatmap melPreview={mel} waveformPreview={wave} />
        <CrossModalAttentionMatrix
          matrix={[
            [0.6, 0.2, 0.2],
            [0.1, 0.7, 0.2],
            [0.2, 0.3, 0.5],
          ]}
        />
      </div>
    );

    expect(screen.getByText("True \\ Pred")).toBeInTheDocument();
    expect(screen.getByText(/Log-Mel Spectrogram/i)).toBeInTheDocument();
    expect(screen.getByText(/Normalized Amplitude Envelope/i)).toBeInTheDocument();
    expect(screen.getByText(/3x3 Cross-Modal Self-Attention Matrix/i)).toBeInTheDocument();
  });
});
