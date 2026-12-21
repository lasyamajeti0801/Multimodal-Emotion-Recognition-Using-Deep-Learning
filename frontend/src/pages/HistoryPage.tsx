import React, { useEffect, useState } from "react";
import { Download, RefreshCw, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard } from "../components/ui";
import { EMOTION_LABELS, type HistoryItem } from "../types/emotion";

export const HistoryPage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [modality, setModality] = useState("");
  const [emotion, setEmotion] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.getHistory({
        modality: modality || undefined,
        emotion: emotion || undefined,
        limit: 100,
      });
      setItems(res.items);
      setTotal(res.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load history");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadHistory();
  }, [modality, emotion]);

  const handleDelete = async (id: number) => {
    try {
      await api.deleteHistoryItem(id);
      await loadHistory();
      onDataMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <div className="space-y-4">
      {error && <ErrorBanner message={error} />}

      <SectionCard
        title={`Prediction History (${total})`}
        subtitle="Filterable audit log persisted in PostgreSQL / SQLite"
        action={
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={modality}
              onChange={(e) => setModality(e.target.value)}
              className="rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs"
            >
              <option value="">All Modalities</option>
              <option value="facial">Facial</option>
              <option value="speech">Speech</option>
              <option value="text">Text</option>
              <option value="multimodal">Multimodal</option>
            </select>
            <select
              value={emotion}
              onChange={(e) => setEmotion(e.target.value)}
              className="rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs capitalize"
            >
              <option value="">All Emotions</option>
              {EMOTION_LABELS.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
            <button
              onClick={() => void loadHistory()}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 dark:border-slate-700 px-2.5 py-1.5 text-xs hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
            <a
              href={api.exportHistoryUrl("csv")}
              className="inline-flex items-center gap-1 rounded-lg bg-slate-800 dark:bg-slate-700 px-3 py-1.5 text-xs font-medium text-white hover:opacity-90"
            >
              <Download className="h-3.5 w-3.5" /> CSV
            </a>
            <a
              href={api.exportHistoryUrl("json")}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 dark:border-slate-700 px-3 py-1.5 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" /> JSON
            </a>
          </div>
        }
      >
        {loading ? (
          <LoadingState label="Loading prediction logs..." />
        ) : items.length === 0 ? (
          <EmptyState
            title="No matching records"
            description="Adjust filters or run new inference queries to populate prediction history."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-3 font-medium">ID</th>
                  <th className="py-2 pr-3 font-medium">Modality</th>
                  <th className="py-2 pr-3 font-medium">Emotion</th>
                  <th className="py-2 pr-3 font-medium">Strategy</th>
                  <th className="py-2 pr-3 font-medium">Input Summary</th>
                  <th className="py-2 pr-3 font-medium">Latency</th>
                  <th className="py-2 pr-3 font-medium">Time</th>
                  <th className="py-2 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody>
                {items.map((row) => (
                  <tr key={row.id} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-2.5 pr-3 font-mono text-slate-500">#{row.id}</td>
                    <td className="py-2.5 pr-3 capitalize font-medium">{row.modality}</td>
                    <td className="py-2.5 pr-3">
                      <EmotionBadge emotion={row.predicted_emotion} confidence={row.confidence} />
                    </td>
                    <td className="py-2.5 pr-3 text-slate-500">{row.fusion_strategy ?? "unimodal"}</td>
                    <td className="py-2.5 pr-3 max-w-xs truncate text-slate-600 dark:text-slate-300">
                      {row.input_summary ?? row.source_type}
                    </td>
                    <td className="py-2.5 pr-3 font-mono">{row.latency_ms} ms</td>
                    <td className="py-2.5 pr-3 text-slate-500">
                      {new Date(row.created_at).toLocaleString()}
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        onClick={() => void handleDelete(row.id)}
                        aria-label={`Delete record ${row.id}`}
                        className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600 dark:hover:bg-rose-950/40"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
};
