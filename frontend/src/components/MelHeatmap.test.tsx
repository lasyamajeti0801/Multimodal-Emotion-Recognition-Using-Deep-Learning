import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { MelHeatmap } from "./MelHeatmap";

describe("MelHeatmap", () => {
  it("renders waveform bars and Mel spectrogram grid summary", () => {
    const mel = [
      [0.1, 0.5, 0.9],
      [0.2, 0.6, 0.8],
    ];
    render(<MelHeatmap melPreview={mel} waveformPreview={[0.2, 0.7, 0.4]} />);
    expect(screen.getByText("Normalized Amplitude Envelope")).toBeInTheDocument();
    expect(screen.getByText("Log-Mel Spectrogram (2 mel bands x 3 frames)")).toBeInTheDocument();
  });
});
