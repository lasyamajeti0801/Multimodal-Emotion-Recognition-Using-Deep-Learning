import React, { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { EmptyState, LoadingState, SectionCard } from "../components/ui";
import type { BenchmarkResponse, DatasetInfo, ExperimentRunItem } from "../types/emotion";

export const ComparisonAndResearchPage: React.FC<{
  mode: "comparison" | "research";
  benchmarks: BenchmarkResponse | null;
  datasets: DatasetInfo[];
  loading: boolean;
}> = ({ mode, benchmarks, datasets, loading }) => {
  const [experimentRuns, setExperimentRuns] = useState<ExperimentRunItem[]>([]);

  useEffect(() => {
    if (mode !== "research") return;
    api
      .getExperiments()
      .then((res) => setExperimentRuns(res.runs ?? []))
      .catch(() => setExperimentRuns([]));
  }, [mode]);
  if (loading && !benchmarks) {
    return <LoadingState label="Loading research experiments..." />;
  }

  const controlled = benchmarks?.controlled_multimodal_split;

  if (!benchmarks?.available || !controlled) {
    return (
      <EmptyState
        title="Experimental benchmark data not found"
        description={
          benchmarks?.message ??
          "Run `python -m experiments.run_benchmarks` to produce genuine model comparison and ablation data."
        }
      />
    );
  }

  const comparisonRows = Object.entries(controlled.models).map(([key, item]) => ({
    key,
    name: item.model_name.replace(" (PyTorch)", "").replace(" Baseline", " (TF)"),
    accuracy: Number((item.metrics.accuracy * 100).toFixed(2)),
    macroF1: Number((item.metrics.macro_f1 * 100).toFixed(2)),
    ece: item.metrics.ece,
    auc: item.metrics.roc_auc_macro ?? 0,
  }));

  const ablationRows = Object.entries(controlled.missing_modality_ablation).map(([subset, val]) => ({
    subset,
    accuracy: Number((val.accuracy * 100).toFixed(2)),
    macroF1: Number((val.macro_f1 * 100).toFixed(2)),
    facialW: Number((val.mean_modality_weights.facial * 100).toFixed(1)),
    speechW: Number((val.mean_modality_weights.speech * 100).toFixed(1)),
    textW: Number((val.mean_modality_weights.text * 100).toFixed(1)),
  }));

  const publicEntries = Object.entries(benchmarks.public_dataset_benchmarks ?? {}).filter(
    ([, val]) => val && typeof val === "object" && "metrics" in val
  );

  if (mode === "comparison") {
    return (
      <div className="space-y-5">
        <SectionCard
          title="Unimodal vs Multimodal & Fusion Strategy Comparison"
          subtitle="Real test-set Accuracy (%) and Macro-F1 (%) across PyTorch, TensorFlow, and Fusion models"
        >
          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonRows} margin={{ top: 10, right: 20, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-12} textAnchor="end" />
                <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                <Bar dataKey="macroF1" name="Macro F1 (%)" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Missing-Modality Robustness Ablation (7 Non-Empty Subsets)"
          subtitle="GatedAttentionFusionNet evaluated with Modality-Dropout masking at test time"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Active Subset</th>
                  <th className="py-2 pr-3 font-medium">Accuracy</th>
                  <th className="py-2 pr-3 font-medium">Macro F1</th>
                  <th className="py-2 pr-3 font-medium">Facial Weight</th>
                  <th className="py-2 pr-3 font-medium">Speech Weight</th>
                  <th className="py-2 font-medium">Text Weight</th>
                </tr>
              </thead>
              <tbody>
                {ablationRows.map((r) => (
                  <tr key={r.subset} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-2 pr-3 font-semibold">{r.subset}</td>
                    <td className="py-2 pr-3 font-mono">{r.accuracy.toFixed(1)}%</td>
                    <td className="py-2 pr-3 font-mono">{r.macroF1.toFixed(1)}%</td>
                    <td className="py-2 pr-3 font-mono">{r.facialW}%</td>
                    <td className="py-2 pr-3 font-mono">{r.speechW}%</td>
                    <td className="py-2 font-mono">{r.textW}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Confidence-Based Selective Prediction (Risk-Coverage)"
          subtitle="Accuracy vs retained coverage when rejecting low-confidence predictions"
        >
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={controlled.confidence_rejection_curve}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="threshold" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="selective_accuracy"
                  name="Selective Accuracy"
                  stroke="#10b981"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="coverage"
                  name="Sample Coverage"
                  stroke="#f59e0b"
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </SectionCard>

        <SectionCard
          title="Public Dataset Benchmarks (GoEmotions & MELD)"
          subtitle="Measured directly on downloaded public train/dev/test splits"
        >
          {publicEntries.length > 0 ? (
            <div className="space-y-3">
              {publicEntries.map(([key, val]) => (
                <div
                  key={key}
                  className="rounded-lg border border-slate-200 dark:border-slate-800 p-3 text-xs space-y-1.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">{val.dataset_name}</span>
                    <span className="font-mono text-sky-600 dark:text-sky-400">
                      Acc: {(val.metrics.accuracy * 100).toFixed(1)}% · F1:{" "}
                      {(val.metrics.macro_f1 * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="text-slate-500">
                    Model: {val.model_name} · Split: {val.train_samples} train / {val.val_samples} dev /{" "}
                    {val.test_samples} test · ROC-AUC: {val.metrics.roc_auc_macro ?? "N/A"} · ECE:{" "}
                    {val.metrics.ece}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              title="No public dataset benchmark records"
              description="Run `python -m experiments.run_benchmarks` with internet access to download GoEmotions and MELD text splits."
            />
          )}
        </SectionCard>
      </div>

      <SectionCard
        title="Dataset Registry & Local Availability"
        subtitle="Supported public corpora, licenses, and leakage-free splitting protocols"
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-3 font-medium">Dataset</th>
                <th className="py-2 pr-3 font-medium">Modalities</th>
                <th className="py-2 pr-3 font-medium">License</th>
                <th className="py-2 pr-3 font-medium">Split Strategy</th>
                <th className="py-2 font-medium">Local Status</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((ds) => (
                <tr key={ds.key} className="border-b border-slate-100 dark:border-slate-800/60">
                  <td className="py-2.5 pr-3 font-semibold">{ds.name}</td>
                  <td className="py-2.5 pr-3 capitalize">{ds.modalities.join(", ")}</td>
                  <td className="py-2.5 pr-3 text-slate-500">{ds.license_info}</td>
                  <td className="py-2.5 pr-3 text-slate-500 max-w-xs">{ds.splitting_strategy}</td>
                  <td className="py-2.5 font-mono">
                    {ds.is_present_locally ? (
                      <span className="text-emerald-600 dark:text-emerald-400">
                        Present ({ds.local_file_count} files)
                      </span>
                    ) : (
                      <span className="text-slate-400">Not downloaded</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {experimentRuns.length > 0 && (
        <SectionCard
          title="Persisted Experiment Runs (Database Log)"
          subtitle="Synchronized from benchmark_summary.json into SQLAlchemy experiment_runs"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Run Name</th>
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 pr-3 font-medium">Accuracy</th>
                  <th className="py-2 pr-3 font-medium">Macro F1</th>
                  <th className="py-2 pr-3 font-medium">ROC-AUC</th>
                  <th className="py-2 font-medium">ECE</th>
                </tr>
              </thead>
              <tbody>
                {experimentRuns.map((run) => (
                  <tr key={run.id} className="border-b border-slate-100 dark:border-slate-800/60">
                    <td className="py-2 pr-3 font-mono text-slate-600 dark:text-slate-300">
                      {run.run_name}
                    </td>
                    <td className="py-2 pr-3 font-medium">{run.model_name}</td>
                    <td className="py-2 pr-3 font-mono">{(run.accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3 font-mono">{(run.macro_f1 * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-3 font-mono">
                      {run.roc_auc != null ? run.roc_auc.toFixed(3) : "N/A"}
                    </td>
                    <td className="py-2 font-mono">{run.ece != null ? run.ece.toFixed(4) : "N/A"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </SectionCard>
      )}
    </div>
  );
};
