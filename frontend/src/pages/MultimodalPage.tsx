import React, { useRef, useState } from "react";
import { GitMerge, Mic, Square, Upload, X } from "lucide-react";
import { api } from "../api/client";
import { CrossModalAttentionMatrix } from "../components/CrossModalAttentionMatrix";
import { ProbabilityChart } from "../components/ProbabilityChart";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard } from "../components/ui";
import type { MultimodalPredictionResponse } from "../types/emotion";
import { WavMicRecorder } from "../utils/wavRecorder";

export const MultimodalPage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioLabel, setAudioLabel] = useState<string>("");
  const [text, setText] = useState("");
  const [strategy, setStrategy] = useState<"attention" | "feature" | "decision">("attention");

  const recorderRef = useRef<WavMicRecorder | null>(null);
  const [recording, setRecording] = useState(false);

  const [result, setResult] = useState<MultimodalPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggleMic = async () => {
    setError(null);
    if (!recording) {
      try {
        const rec = new WavMicRecorder();
        await rec.start();
        recorderRef.current = rec;
        setRecording(true);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Microphone access denied");
      }
    } else if (recorderRef.current) {
      const wav = await recorderRef.current.stop();
      setRecording(false);
      setAudioBlob(wav);
      setAudioLabel("mic_recording.wav");
    }
  };

  const runFusion = async () => {
    if (!imageFile && !audioBlob && !text.trim()) {
      setError("Provide at least one modality (Image, Speech, or Text) to run multimodal fusion.");
      return;
    }
    setError(null);
    setLoading(true);
    try {
      const res = await api.predictMultimodal({
        image: imageFile,
        audio: audioBlob,
        text,
        strategy,
      });
      setResult(res);
      onDataMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Multimodal fusion failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <SectionCard
          title="Multimodal Inputs & Missing-Modality Controls"
          subtitle="Provide any subset (1, 2, or all 3 modalities) to test missing-modality robustness"
          className="lg:col-span-5"
        >
          <div className="space-y-4">
            {/* Facial input */}
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
              <div className="flex items-center justify-between text-xs font-semibold">
                <span>1. Facial Modality (Optional)</span>
                {imageFile && (
                  <button
                    onClick={() => setImageFile(null)}
                    className="inline-flex items-center gap-1 text-[11px] text-rose-500"
                  >
                    <X className="h-3 w-3" /> Clear
                  </button>
                )}
              </div>
              <label className="mt-2 flex cursor-pointer items-center gap-2 rounded-md border border-dashed border-slate-300 dark:border-slate-700 px-3 py-2 text-xs text-slate-600 dark:text-slate-300 hover:border-sky-500">
                <Upload className="h-3.5 w-3.5 text-sky-500" />
                <span>{imageFile ? imageFile.name : "Select face image (PNG/JPG)"}</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => setImageFile(e.target.files?.[0] ?? null)}
                />
              </label>
            </div>

            {/* Speech input */}
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
              <div className="flex items-center justify-between text-xs font-semibold">
                <span>2. Speech Modality (Optional)</span>
                {audioBlob && (
                  <button
                    onClick={() => {
                      setAudioBlob(null);
                      setAudioLabel("");
                    }}
                    className="inline-flex items-center gap-1 text-[11px] text-rose-500"
                  >
                    <X className="h-3 w-3" /> Clear
                  </button>
                )}
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => void toggleMic()}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium text-white ${
                    recording ? "bg-rose-600" : "bg-slate-800 dark:bg-slate-700"
                  }`}
                >
                  {recording ? <Square className="h-3 w-3" /> : <Mic className="h-3 w-3" />}
                  {recording ? "Stop Mic" : "Record Mic"}
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-slate-300 dark:border-slate-700 px-3 py-1.5 text-xs">
                  <Upload className="h-3 w-3 text-sky-500" />
                  <span>{audioLabel || "Upload WAV/Audio"}</span>
                  <input
                    type="file"
                    accept="audio/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        setAudioBlob(f);
                        setAudioLabel(f.name);
                      }
                    }}
                  />
                </label>
              </div>
            </div>

            {/* Text input */}
            <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
              <div className="flex items-center justify-between text-xs font-semibold mb-2">
                <span>3. Text Modality (Optional)</span>
                {text && (
                  <button onClick={() => setText("")} className="text-[11px] text-rose-500">
                    Clear
                  </button>
                )}
              </div>
              <textarea
                rows={3}
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Enter accompanying transcript or text..."
                className="w-full rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 p-2 text-xs focus:outline-none focus:ring-2 focus:ring-sky-500"
              />
            </div>

            {/* Fusion strategy selector */}
            <div>
              <label className="block text-xs font-semibold mb-1.5">Fusion Architecture</label>
              <div className="grid grid-cols-3 gap-2">
                {(
                  [
                    { id: "attention", label: "Gated Attention" },
                    { id: "feature", label: "Feature Concat" },
                    { id: "decision", label: "Decision Late" },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setStrategy(opt.id)}
                    className={`rounded-lg border px-2 py-2 text-xs font-medium transition ${
                      strategy === opt.id
                        ? "border-sky-500 bg-sky-500/10 text-sky-600 dark:text-sky-400"
                        : "border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-300"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              onClick={() => void runFusion()}
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50 transition"
            >
              <GitMerge className="h-4 w-4" /> Run Multimodal Fusion Inference
            </button>
          </div>
        </SectionCard>

        <SectionCard
          title="Fused Prediction, Modality Attention & Explainability"
          subtitle="Unified decision with strategy comparison and uncertainty telemetry"
          className="lg:col-span-7"
        >
          {loading ? (
            <LoadingState label="Extracting unimodal representations and running cross-modal fusion..." />
          ) : result ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <EmotionBadge emotion={result.emotion} confidence={result.confidence} />
                  <span className="rounded-md bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-[11px] font-medium capitalize">
                    Reliability: {result.confidence_tier}
                  </span>
                </div>
                <span className="font-mono text-xs text-slate-500">
                  Entropy: {result.uncertainty_entropy} · {result.latency_ms} ms
                </span>
              </div>

              <div className="rounded-lg border border-sky-200 dark:border-sky-900/60 bg-sky-50/70 dark:bg-sky-950/30 p-3 text-xs text-slate-700 dark:text-slate-200">
                {result.explanation_summary}
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div>
                  <div className="mb-2 text-xs font-semibold">Fused Probability Distribution</div>
                  <ProbabilityChart probabilities={result.probabilities} height={200} />
                </div>

                <div className="space-y-3">
                  <div className="text-xs font-semibold">Gated Modality Contribution Weights</div>
                  {["facial", "speech", "text"].map((mod) => {
                    const w = result.modality_weights[mod] ?? 0;
                    const isActive = result.active_modalities.includes(mod);
                    return (
                      <div key={mod} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="capitalize">
                            {mod}{" "}
                            <span className="text-[10px] text-slate-400">
                              ({isActive ? "active" : "masked"})
                            </span>
                          </span>
                          <span className="font-mono">{(w * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-200 dark:bg-slate-800">
                          <div
                            className={`h-2 rounded-full ${
                              isActive ? "bg-sky-500" : "bg-slate-400/40"
                            }`}
                            style={{ width: `${Math.round(w * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}

                  {result.shapley_shares && (
                    <div className="pt-2">
                      <div className="mb-1.5 text-xs font-semibold">
                        Exact Cooperative-Game Shapley Shares
                      </div>
                      <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
                        {["facial", "speech", "text"].map((mod) => (
                          <div
                            key={mod}
                            className="rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-2"
                          >
                            <div className="capitalize text-slate-500">{mod}</div>
                            <div className="font-mono font-semibold text-sky-600 dark:text-sky-400">
                              {((result.shapley_shares?.[mod] ?? 0) * 100).toFixed(1)}%
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {result.cross_modal_attention && (
                    <CrossModalAttentionMatrix matrix={result.cross_modal_attention} />
                  )}

                  <div className="pt-2">
                    <div className="mb-1.5 text-xs font-semibold">
                      Fusion Strategy Comparison (Same Input)
                    </div>
                    <div className="space-y-1.5">
                      {Object.entries(result.strategy_comparison).map(([strat, val]) => (
                        <div
                          key={strat}
                          className="flex items-center justify-between rounded border border-slate-200 dark:border-slate-800 px-2.5 py-1.5 text-xs"
                        >
                          <span className="font-medium capitalize">{strat.replace("_", " ")}</span>
                          <EmotionBadge emotion={val.emotion} confidence={val.confidence} />
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <EmptyState
              title="Ready for Multimodal Fusion"
              description="Upload an image, record or upload speech, and/or enter text on the left, then click Run Multimodal Fusion Inference."
            />
          )}
        </SectionCard>
      </div>
    </div>
  );
};
