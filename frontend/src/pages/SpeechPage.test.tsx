import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { SpeechPage } from "./SpeechPage";

describe("SpeechPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("uploads an audio file and renders spectrogram, pitch, and acoustic saliency", async () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve(
        new Response(
          JSON.stringify({
            modality: "speech",
            emotion: "angry",
            confidence: 0.87,
            probabilities: {
              angry: 0.87,
              disgust: 0.02,
              fear: 0.03,
              happy: 0.02,
              neutral: 0.02,
              sad: 0.02,
              surprise: 0.02,
            },
            acoustic_summary: {
              mean_pitch_hz: 242.5,
              spectral_centroid_hz: 1850.0,
              rms_energy_mean: 0.081,
            },
            mel_preview: [[0.2, 0.7], [0.4, 0.9]],
            waveform_preview: [0.1, 0.5, 0.8],
            temporal_attention: [0.2, 0.8],
            feature_importance: { mfcc: 0.45, mel_spectrogram: 0.35, prosody_pitch_energy: 0.2 },
            model_name: "SpeechCNNBiLSTM (PyTorch + Librosa)",
            checkpoint_loaded: true,
            latency_ms: 19.4,
          }),
          { status: 200 }
        )
      )
    );
    vi.stubGlobal("fetch", fetchMock);

    const { container } = render(<SpeechPage onDataMutated={() => {}} />);
    expect(screen.getByText(/No speech clip analyzed yet/i)).toBeInTheDocument();

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const file = new File([new Uint8Array([82, 73, 70, 70])], "angry.wav", { type: "audio/wav" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    await waitFor(() => {
      expect(screen.getByText("242.5 Hz")).toBeInTheDocument();
      expect(screen.getByText(/Acoustic Feature-Group Attribution/i)).toBeInTheDocument();
    });
  });
});
