import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const mockFetch = vi.fn();

describe("MER Research Dashboard", () => {
  beforeEach(() => {
    mockFetch.mockReset();
    vi.stubGlobal("fetch", mockFetch);

    mockFetch.mockImplementation((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              status: "ok",
              app_name: "MER API",
              version: "1.0.0",
              database_connected: true,
              checkpoints: { facial: true, speech: true, text: true, fusion_attention: true },
              emotion_labels: ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
              benchmarks_available: false,
              extra: { device: "cpu" },
            }),
            { status: 200 }
          )
        );
      }
      if (url.endsWith("/analytics/overview")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              total_predictions: 2,
              average_confidence: 0.84,
              average_latency_ms: 14.5,
              emotion_distribution: [
                { emotion: "happy", count: 2, color: "#f59e0b" },
                { emotion: "sad", count: 0, color: "#3b82f6" },
              ],
              modality_breakdown: [{ modality: "text", count: 2 }],
              recent_predictions: [],
            }),
            { status: 200 }
          )
        );
      }
      if (url.endsWith("/analytics/benchmarks")) {
        return Promise.resolve(
          new Response(JSON.stringify({ available: false, message: "No benchmarks yet." }), {
            status: 200,
          })
        );
      }
      if (url.endsWith("/datasets")) {
        return Promise.resolve(new Response(JSON.stringify({ datasets: [] }), { status: 200 }));
      }
      if (url.endsWith("/predict/text")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              modality: "text",
              emotion: "happy",
              confidence: 0.91,
              probabilities: {
                angry: 0.01,
                disgust: 0.01,
                fear: 0.01,
                happy: 0.91,
                neutral: 0.03,
                sad: 0.01,
                surprise: 0.02,
              },
              tokens: ["thrilled", "today"],
              token_attributions: [
                { token: "thrilled", weight: 0.72 },
                { token: "today", weight: 0.28 },
              ],
              model_name: "TextBiGRUAttention (PyTorch)",
              checkpoint_loaded: true,
              latency_ms: 6.4,
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response(JSON.stringify({ total: 0, items: [] }), { status: 200 }));
    });
  });

  it("renders overview stats and navigates to Text Analysis to run inference", async () => {
    render(<App />);
    await waitFor(
      () => {
        expect(screen.getByText("Total Logged Inferences")).toBeInTheDocument();
        expect(screen.getByText("84.0%")).toBeInTheDocument();
      },
      { timeout: 12000 }
    );

    fireEvent.click(screen.getByRole("button", { name: /Text Analysis/i }));
    const textarea = await screen.findByPlaceholderText(/Enter an utterance/i, {}, { timeout: 12000 });
    fireEvent.change(textarea, { target: { value: "I feel thrilled today!" } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze Text Emotion/i }));

    await waitFor(
      () => {
        expect(screen.getByText(/Token-Level Attention Saliency/i)).toBeInTheDocument();
        expect(screen.getByText("thrilled")).toBeInTheDocument();
      },
      { timeout: 12000 }
    );

    fireEvent.click(screen.getByRole("button", { name: /Toggle theme/i }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem("mer_theme")).toBe("dark");
  });
});
