import React, { useRef, useState } from "react";
import { Mic, Square, Upload } from "lucide-react";
import { api } from "../api/client";
import { MelHeatmap } from "../components/MelHeatmap";
import { ProbabilityChart } from "../components/ProbabilityChart";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard } from "../components/ui";
import type { SpeechPredictionResponse } from "../types/emotion";
import { WavMicRecorder } from "../utils/wavRecorder";

export const SpeechPage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const recorderRef = useRef<WavMicRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  const [result, setResult] = useState<SpeechPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runSpeechAnalysis = async (blob: Blob, filename: string, sourceType: string) => {
    setError(null);
    setLoading(true);
    try {
      const res = await api.predictSpeech(blob, filename, sourceType);
      setResult(res);
      onDataMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Speech emotion analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const toggleMic = async () => {
    setError(null);
    if (!recording) {
      try {
        const rec = new WavMicRecorder();
        await rec.start();
        recorderRef.current = rec;
        setRecording(true);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Microphone access denied.");
      }
    } else if (recorderRef.current) {
      const wavBlob = await recorderRef.current.stop();
      setRecording(false);
      await runSpeechAnalysis(wavBlob, "mic_recording.wav", "microphone");
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Speech Audio Capture & Upload"
          subtitle="16 kHz PCM microphone recorder or WAV/FLAC/OGG file upload"
        >
          <div className="flex flex-wrap gap-3">
            <button
              onClick={() => void toggleMic()}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold text-white transition ${
                recording ? "bg-rose-600 hover:bg-rose-500" : "bg-sky-600 hover:bg-sky-500"
              }`}
            >
              {recording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
              {recording ? "Stop & Analyze Recording" : "Record from Microphone"}
            </button>

            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-300 dark:border-slate-700 px-4 py-2.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800 transition">
              <Upload className="h-3.5 w-3.5 text-sky-500" />
              <span>Upload Audio File</span>
              <input
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void runSpeechAnalysis(f, f.name, "audio_upload");
                }}
              />
            </label>
          </div>

          {result && (
            <div className="mt-5 space-y-4">
              <MelHeatmap
                melPreview={result.mel_preview}
                waveformPreview={result.waveform_preview}
              />

              <div className="grid grid-cols-3 gap-2 text-xs">
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                  <div className="text-slate-500">Mean Pitch (F0)</div>
                  <div className="mt-0.5 font-mono font-semibold">
                    {result.acoustic_summary.mean_pitch_hz} Hz
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                  <div className="text-slate-500">Spectral Centroid</div>
                  <div className="mt-0.5 font-mono font-semibold">
                    {result.acoustic_summary.spectral_centroid_hz} Hz
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5">
                  <div className="text-slate-500">RMS Energy</div>
                  <div className="mt-0.5 font-mono font-semibold">
                    {result.acoustic_summary.rms_energy_mean}
                  </div>
                </div>
              </div>
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Speech Emotion Prediction & Acoustic Saliency"
          subtitle="CNN-BiLSTM with Temporal Attention & feature-group attribution"
        >
          {loading ? (
            <LoadingState label="Extracting MFCC, Mel-spectrogram, and F0 pitch..." />
          ) : result ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <EmotionBadge emotion={result.emotion} confidence={result.confidence} />
                <span className="font-mono text-xs text-slate-500">{result.latency_ms} ms</span>
              </div>

              <ProbabilityChart probabilities={result.probabilities} />

              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
                <div className="mb-2 text-xs font-semibold">Acoustic Feature-Group Attribution</div>
                <div className="space-y-2">
                  {Object.entries(result.feature_importance).map(([feat, weight]) => (
                    <div key={feat} className="space-y-1">
                      <div className="flex justify-between text-[11px]">
                        <span className="capitalize text-slate-600 dark:text-slate-300">
                          {feat.replace(/_/g, " ")}
                        </span>
                        <span className="font-mono">{(weight * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-slate-800">
                        <div
                          className="h-1.5 rounded-full bg-sky-500"
                          style={{ width: `${Math.round(weight * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <EmptyState
              title="No speech clip analyzed yet"
              description="Record audio from your microphone or upload a WAV/FLAC/OGG file to inspect MFCC/Mel heatmaps and emotion scores."
            />
          )}
        </SectionCard>
      </div>
    </div>
  );
};
