import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { FacialPage } from "./FacialPage";

describe("FacialPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal("URL", { ...URL, createObjectURL: vi.fn(() => "blob:mock-face") });
  });

  it("renders empty state initially and displays prediction + Grad-CAM on upload", async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            modality: "facial",
            emotion: "happy",
            confidence: 0.92,
            probabilities: {
              angry: 0.01,
              disgust: 0.01,
              fear: 0.01,
              happy: 0.92,
              neutral: 0.03,
              sad: 0.01,
              surprise: 0.01,
            },
            face_detected: true,
            face_box: { x: 10, y: 10, width: 48, height: 48 },
            gradcam_overlay: "data:image/png;base64,AAAA",
            facial_geometry: {
              eyes_detected: 2,
              smile_detected: true,
              brow_contrast: 0.125,
              mouth_openness_proxy: 0.34,
              upper_lower_energy_ratio: 1.05,
              facial_symmetry_score: 0.942,
            },
            model_name: "FacialSEResNet (PyTorch)",
            checkpoint_loaded: true,
            latency_ms: 11.2,
          }),
          { status: 200 }
        )
      )
    );
    vi.stubGlobal("fetch", fetchMock);

    const { container } = render(<FacialPage onDataMutated={() => {}} />);
    expect(screen.getByText(/No facial image analyzed yet/i)).toBeInTheDocument();

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "smile.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByText("Frontal Face Detected")).toBeInTheDocument();
      expect(screen.getByAltText("Grad-CAM facial saliency")).toBeInTheDocument();
      expect(screen.getByText("94.2%")).toBeInTheDocument();
    });
  });
});
