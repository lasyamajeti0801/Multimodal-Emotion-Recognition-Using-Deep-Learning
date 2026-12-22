import React, { useState } from "react";
import { Send } from "lucide-react";
import { api } from "../api/client";
import { ProbabilityChart } from "../components/ProbabilityChart";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard } from "../components/ui";
import type { TextPredictionResponse } from "../types/emotion";

const SAMPLE_PROMPTS = [
  "I am genuinely thrilled and grateful for how cleanly the multimodal fusion experiment performed!",
  "This constant failure is infuriating and completely unacceptable right now.",
  "I feel deeply heartbroken and disappointed after hearing that news.",
  "Whoa! I never expected such a shocking announcement today!",
];

export const TextPage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const [text, setText] = useState("");
  const [xaiMethod, setXaiMethod] = useState<"attention" | "occlusion">("attention");
  const [result, setResult] = useState<TextPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!text.trim()) return;
    setError(null);
    setLoading(true);
    try {
      const res = await api.predictText(text.trim(), xaiMethod);
      setResult(res);
      onDataMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Text classification failed");
    } finally {
      setLoading(false);
    }
  };

  const maxWeight = Math.max(
    0.01,
    ...(result?.token_attributions.map((t) => t.weight) ?? [0.01])
  );

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Text Utterance Input"
          subtitle="NLP preprocessing + Transformer / BiGRU-Attention classification"
        >
          <form onSubmit={handleAnalyze} className="space-y-3">
            <textarea
              rows={5}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Enter an utterance, review, or dialogue line to analyze..."
              className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 p-3 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="submit"
                  disabled={loading || !text.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50 transition"
                >
                  <Send className="h-3.5 w-3.5" /> Analyze Text Emotion
                </button>
                <div className="inline-flex rounded-lg border border-slate-300 dark:border-slate-700 p-0.5 text-[11px]">
                  {(["attention", "occlusion"] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setXaiMethod(m)}
                      className={`rounded-md px-2 py-1 capitalize transition ${
                        xaiMethod === m
                          ? "bg-sky-500/15 font-semibold text-sky-600 dark:text-sky-400"
                          : "text-slate-500"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>
              <span className="text-[11px] text-slate-500">{text.length} / 4000 chars</span>
            </div>
          </form>

          <div className="mt-4">
            <div className="mb-2 text-[11px] font-medium text-slate-500">Quick Research Examples</div>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLE_PROMPTS.map((sample, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setText(sample)}
                  className="rounded-md border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 px-2.5 py-1 text-left text-[11px] text-slate-600 dark:text-slate-300 hover:border-sky-500 transition"
                >
                  Example {i + 1}
                </button>
              ))}
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="Text Prediction & Token Attribution XAI"
          subtitle="Attention weights highlighting influential emotion-bearing tokens"
        >
          {loading ? (
            <LoadingState label="Running NLP preprocessing and neural text encoder..." />
          ) : result ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <EmotionBadge emotion={result.emotion} confidence={result.confidence} />
                <span className="font-mono text-xs text-slate-500">
                  {result.latency_ms} ms · {result.model_name}
                </span>
              </div>

              <ProbabilityChart probabilities={result.probabilities} />

              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
                <div className="mb-2 text-xs font-semibold">Token-Level Attention Saliency</div>
                <div className="flex flex-wrap gap-1.5">
                  {result.token_attributions.map((item, idx) => {
                    const alpha = 0.1 + 0.75 * (item.weight / maxWeight);
                    return (
                      <span
                        key={`${item.token}-${idx}`}
                        title={`Attention weight: ${(item.weight * 100).toFixed(1)}%`}
                        className="rounded px-2 py-0.5 text-xs font-medium text-slate-900 dark:text-slate-50"
                        style={{ backgroundColor: `rgba(14, 165, 233, ${alpha.toFixed(2)})` }}
                      >
                        {item.token}
                        <span className="ml-1 font-mono text-[10px] opacity-75">
                          {(item.weight * 100).toFixed(0)}%
                        </span>
                      </span>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : (
            <EmptyState
              title="No text analyzed yet"
              description="Submit text on the left to view emotion probabilities and token-level attention saliency."
            />
          )}
        </SectionCard>
      </div>
    </div>
  );
};
