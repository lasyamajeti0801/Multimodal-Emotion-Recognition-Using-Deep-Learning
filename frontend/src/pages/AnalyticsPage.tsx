import React, { useState } from "react";
import { ConfusionMatrixChart } from "../components/ConfusionMatrixChart";
import { RocCurveChart } from "../components/RocCurveChart";
import { EmptyState, LoadingState, SectionCard, StatCard } from "../components/ui";
import type { BenchmarkResponse } from "../types/emotion";

export const AnalyticsPage: React.FC<{
  benchmarks: BenchmarkResponse | null;
  loading: boolean;
}> = ({ benchmarks, loading }) => {
  const controlled = benchmarks?.controlled_multimodal_split;
  const modelKeys = controlled ? Object.keys(controlled.models) : [];
  const [selectedKey, setSelectedKey] = useState<string>("fusion_gated_attention");

  if (loading && !benchmarks) {
    return <LoadingState label="Loading evaluation benchmarks..." />;
  }

  if (!benchmarks?.available || !controlled) {
    return (
      <EmptyState
        title="No benchmark results available yet"
        description={
          benchmarks?.message ??
          "Run `python -m experiments.run_benchmarks` to generate real confusion matrices, ROC curves, and F1 metrics."
        }
      />
    );
  }

  const activeKey = modelKeys.includes(selectedKey) ? selectedKey : modelKeys[0];
  const activeModel = controlled.models[activeKey];
  const m = activeModel.metrics;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4">
        <div>
          <div className="text-xs font-medium text-slate-500">Evaluated Split</div>
          <div className="text-sm font-semibold">
            {controlled.dataset_name} ({controlled.test_samples} held-out test samples)
          </div>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-xs font-medium text-slate-500">Inspect Model:</label>
          <select
            value={activeKey}
            onChange={(e) => setSelectedKey(e.target.value)}
            className="rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-1.5 text-xs font-medium"
          >
            {modelKeys.map((k) => (
              <option key={k} value={k}>
                {controlled.models[k].model_name}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        <StatCard label="Accuracy" value={`${(m.accuracy * 100).toFixed(1)}%`} />
        <StatCard label="Macro F1" value={`${(m.macro_f1 * 100).toFixed(1)}%`} />
        <StatCard label="Macro Precision" value={`${(m.macro_precision * 100).toFixed(1)}%`} />
        <StatCard
          label="Macro ROC-AUC"
          value={m.roc_auc_macro != null ? m.roc_auc_macro.toFixed(3) : "N/A"}
        />
        <StatCard label="Calibration ECE" value={m.ece.toFixed(4)} sub={`Brier: ${m.brier_score.toFixed(3)}`} />
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Confusion Matrix (7 Ekman Emotions)"
          subtitle="Held-out test set counts; diagonal indicates correct classifications"
        >
          <ConfusionMatrixChart matrix={m.confusion_matrix} />
        </SectionCard>

        <SectionCard
          title="One-vs-Rest ROC Curves"
          subtitle="Per-class TPR vs FPR with AUC scores"
        >
          <RocCurveChart rocCurves={m.roc_curves} />
        </SectionCard>
      </div>

      <SectionCard
        title="Per-Class Precision, Recall, F1-Score & ROC-AUC"
        subtitle={`Detailed breakdown for ${activeModel.model_name}`}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-500">
                <th className="py-2 pr-4 font-medium">Emotion</th>
                <th className="py-2 pr-4 font-medium">Precision</th>
                <th className="py-2 pr-4 font-medium">Recall</th>
                <th className="py-2 pr-4 font-medium">F1-Score</th>
                <th className="py-2 pr-4 font-medium">ROC-AUC</th>
                <th className="py-2 font-medium">Support</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(m.per_class).map(([cls, stats]) => (
                <tr key={cls} className="border-b border-slate-100 dark:border-slate-800/60">
                  <td className="py-2 pr-4 font-semibold capitalize">{cls}</td>
                  <td className="py-2 pr-4 font-mono">{(stats.precision * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-4 font-mono">{(stats.recall * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-4 font-mono">{(stats.f1 * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-4 font-mono">{stats.roc_auc.toFixed(3)}</td>
                  <td className="py-2 font-mono">{stats.support}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  );
};
