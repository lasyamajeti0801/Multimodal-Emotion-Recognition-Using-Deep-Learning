import React from "react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EMOTION_COLORS, EMOTION_LABELS, type EmotionLabel } from "../types/emotion";

export const ProbabilityChart: React.FC<{
  probabilities: Record<string, number>;
  height?: number;
}> = ({ probabilities, height = 220 }) => {
  const data = EMOTION_LABELS.map((label) => ({
    emotion: label,
    pct: Number(((probabilities[label] ?? 0) * 100).toFixed(2)),
    color: EMOTION_COLORS[label as EmotionLabel],
  })).sort((a, b) => b.pct - a.pct);

  return (
    <div style={{ width: "100%", height }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, left: 16, bottom: 4 }}>
          <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={{ fontSize: 11 }} />
          <YAxis
            type="category"
            dataKey="emotion"
            width={72}
            tick={{ fontSize: 11 }}
            tickFormatter={(v) => String(v).charAt(0).toUpperCase() + String(v).slice(1)}
          />
          <Tooltip formatter={(val: number) => [`${val.toFixed(2)}%`, "Probability"]} />
          <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
            {data.map((entry) => (
              <Cell key={entry.emotion} fill={entry.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};
