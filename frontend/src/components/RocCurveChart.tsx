import React from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EMOTION_COLORS, EMOTION_LABELS, type EmotionLabel } from "../types/emotion";

export const RocCurveChart: React.FC<{
  rocCurves: Record<string, { fpr: number[]; tpr: number[]; auc: number[] }>;
}> = ({ rocCurves }) => {
  // Build unified FPR grid [0, 0.05, ..., 1.0] for clean multi-line Recharts plotting
  const grid = Array.from({ length: 21 }, (_, i) => Number((i * 0.05).toFixed(2)));
  const rows = grid.map((fprTarget) => {
    const point: Record<string, number> = { fpr: fprTarget, baseline: fprTarget };
    for (const label of EMOTION_LABELS) {
      const curve = rocCurves[label];
      if (!curve || curve.fpr.length === 0) continue;
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let j = 0; j < curve.fpr.length; j++) {
        const d = Math.abs(curve.fpr[j] - fprTarget);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = j;
        }
      }
      point[label] = Number(curve.tpr[bestIdx].toFixed(3));
    }
    return point;
  });

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
          <XAxis dataKey="fpr" tick={{ fontSize: 11 }} label={{ value: "FPR", position: "insideBottom", offset: -2, fontSize: 11 }} />
          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "TPR", angle: -90, position: "insideLeft", fontSize: 11 }} />
          <Tooltip />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line type="linear" dataKey="baseline" stroke="#94a3b8" strokeDasharray="4 4" dot={false} name="Random (0.50)" />
          {EMOTION_LABELS.filter((l) => rocCurves[l]).map((label) => {
            const auc = rocCurves[label].auc?.[0];
            return (
              <Line
                key={label}
                type="monotone"
                dataKey={label}
                stroke={EMOTION_COLORS[label as EmotionLabel]}
                strokeWidth={2}
                dot={false}
                name={`${label} (${auc?.toFixed(2) ?? "-"})`}
              />
            );
          })}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};
