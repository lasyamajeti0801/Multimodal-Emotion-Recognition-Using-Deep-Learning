import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { HistoryPage } from "./HistoryPage";

describe("HistoryPage interactions", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("filters by modality and deletes a history record", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (init?.method === "DELETE") {
        return Promise.resolve(new Response(JSON.stringify({ deleted: true, id: 10 }), { status: 200 }));
      }
      if (url.includes("modality=text")) {
        return Promise.resolve(new Response(JSON.stringify({ total: 0, items: [] }), { status: 200 }));
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            total: 1,
            items: [
              {
                id: 10,
                created_at: new Date().toISOString(),
                modality: "facial",
                fusion_strategy: null,
                predicted_emotion: "happy",
                confidence: 0.94,
                uncertainty_entropy: null,
                confidence_tier: null,
                probabilities: {},
                active_modalities: ["facial"],
                modality_weights: null,
                xai_summary: null,
                input_summary: "smile.png",
                latency_ms: 14.1,
                source_type: "image_upload",
              },
            ],
          }),
          { status: 200 }
        )
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const onMutated = vi.fn();
    render(<HistoryPage onDataMutated={onMutated} />);

    await waitFor(() => {
      expect(screen.getByText("smile.png")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Delete record 10" }));
    await waitFor(() => {
      expect(onMutated).toHaveBeenCalledTimes(1);
    });

    const selects = screen.getAllByRole("combobox");
    fireEvent.change(selects[0], { target: { value: "text" } });
    await waitFor(() => {
      expect(screen.getByText("No matching records")).toBeInTheDocument();
    });
  });
});
