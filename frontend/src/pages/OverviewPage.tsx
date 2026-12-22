import React from "react";
import { Activity, CheckCircle2, Cpu, Database, Layers, Zap } from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { EmotionBadge, EmptyState, LoadingState, SectionCard, StatCard } from "../components/ui";
import type { HealthStatus, OverviewAnalytics } from "../types/emotion";

export const OverviewPage: React.FC<{
  health: HealthStatus | null;
  overview: OverviewAnalytics | null;
  loading: boolean;
  onNavigate: (tab: string) => void;
}> = ({ health, overview, loading, onNavigate }) => {
  if (loading && !overview) {
    return <LoadingState label="Loading system overview..." />;
  }

  const ckpts = health?.checkpoints ?? {};
  const loadedCount = Object.values(ckpts).filter(Boolean).length;
  const totalCkpts = Object.keys(ckpts).length || 4;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="Total Logged Inferences"
          value={overview?.total_predictions ?? 0}
          sub="Persisted in SQLAlchemy DB"
          icon={<Database className="h-4 w-4 text-sky-500" />}
        />
        <StatCard
          label="Mean Prediction Confidence"
          value={
            overview?.average_confidence != null
              ? `${(overview.average_confidence * 100).toFixed(1)}%`
              : "No data yet"
          }
          sub="Across recorded sessions"
          icon={<Activity className="h-4 w-4 text-emerald-500" />}
        />
        <StatCard
          label="Mean Inference Latency"
          value={
            overview?.average_latency_ms != null
              ? `${overview.average_latency_ms.toFixed(1)} ms`
              : "No data yet"
          }
          sub={`Device: ${health?.extra?.device ?? "cpu"}`}
          icon={<Zap className="h-4 w-4 text-amber-500" />}
        />
        <StatCard
          label="Trained Checkpoints Ready"
          value={`${loadedCount} / ${totalCkpts}`}
          sub={health?.benchmarks_available ? "Benchmarks exported" : "Benchmarks pending"}
          icon={<Cpu className="h-4 w-4 text-violet-500" />}
        />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <SectionCard
          title="Observed Emotion Distribution"
          subtitle="Computed from persisted prediction history (no synthetic counts)"
          className="lg:col-span-2"
        >
          {overview && overview.total_predictions > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={overview.emotion_distribution}>
                  <XAxis
                    dataKey="emotion"
                    tick={{ fontSize: 12 }}
                    tickFormatter={(v) => String(v).charAt(0).toUpperCase() + String(v).slice(1)}
                  />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {overview.emotion_distribution.map((d) => (
                      <Cell key={d.emotion} fill={d.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No predictions recorded yet"
              description="Run an image, speech, text, or multimodal prediction to populate live emotion distribution analytics."
            />
          )}
        </SectionCard>

        <SectionCard title="Model Readiness & Quick Launch" subtitle="Loaded weights and modalities">
          <div className="space-y-2.5">
            {Object.entries(ckpts).map(([key, ready]) => (
              <div
                key={key}
                className="flex items-center justify-between rounded-lg border border-slate-200 dark:border-slate-800 px-3 py-2 text-xs"
              >
                <span className="font-medium capitalize text-slate-700 dark:text-slate-200">
                  {key.replace("_", " ")}
                </span>
                <span
                  className={`inline-flex items-center gap-1 font-medium ${
                    ready ? "text-emerald-600 dark:text-emerald-400" : "text-amber-600"
                  }`}
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {ready ? "Trained" : "Untrained Init"}
                </span>
              </div>
            ))}
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2">
            {[
              { id: "realtime", label: "Real-Time Lab" },
              { id: "multimodal", label: "Multimodal Studio" },
              { id: "analytics", label: "ROC & Matrices" },
              { id: "research", label: "Ablation Studies" },
            ].map((btn) => (
              <button
                key={btn.id}
                onClick={() => onNavigate(btn.id)}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
              >
                <Layers className="h-3.5 w-3.5 text-sky-500" />
                {btn.label}
              </button>
            ))}
          </div>
        </SectionCard>
      </div>

      <SectionCard
        title="Recent Inference Activity"
        subtitle="Latest predictions logged to the backend database"
      >
        {overview && overview.recent_predictions.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3 font-medium">ID</th>
                  <th className="py-2 pr-3 font-medium">Modality</th>
                  <th className="py-2 pr-3 font-medium">Prediction</th>
                  <th className="py-2 pr-3 font-medium">Source</th>
                  <th className="py-2 pr-3 font-medium">Latency</th>
                  <th className="py-2 font-medium">Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {overview.recent_predictions.map((item) => (
                  <tr
                    key={item.id}
                    className="border-b border-slate-100 dark:border-slate-800/60"
                  >
                    <td className="py-2.5 pr-3 font-mono text-slate-500">#{item.id}</td>
                    <td className="py-2.5 pr-3 capitalize font-medium">{item.modality}</td>
                    <td className="py-2.5 pr-3">
                      <EmotionBadge emotion={item.predicted_emotion} confidence={item.confidence} />
                    </td>
                    <td className="py-2.5 pr-3 text-slate-500">{item.source_type}</td>
                    <td className="py-2.5 pr-3 font-mono">{item.latency_ms} ms</td>
                    <td className="py-2.5 text-slate-500">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No inference history yet"
            description="Predictions from Facial, Speech, Text, Multimodal, or Real-Time Studio will appear here."
          />
        )}
      </SectionCard>
    </div>
  );
};
