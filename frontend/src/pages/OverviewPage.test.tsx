import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { OverviewPage } from "./OverviewPage";

describe("OverviewPage", () => {
  it("renders checkpoint readiness and navigates via quick-launch buttons", () => {
    const onNavigate = vi.fn();
    render(
      <OverviewPage
        health={{
          status: "ok",
          app_name: "MER",
          version: "1.0.0",
          database_connected: true,
          checkpoints: { facial: true, speech: true, text: true, fusion_attention: true },
          emotion_labels: ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
          benchmarks_available: true,
          extra: { device: "cpu" },
        }}
        overview={{
          total_predictions: 0,
          average_confidence: null,
          average_latency_ms: null,
          emotion_distribution: [],
          modality_breakdown: [],
          recent_predictions: [],
        }}
        loading={false}
        onNavigate={onNavigate}
      />
    );

    expect(screen.getByText("4 / 4")).toBeInTheDocument();
    expect(screen.getByText("No predictions recorded yet")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Real-Time Lab/i }));
    expect(onNavigate).toHaveBeenCalledWith("realtime");
  });
});
