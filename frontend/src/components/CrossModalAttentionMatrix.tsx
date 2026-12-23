import React from "react";

const MODALITIES = ["Facial", "Speech", "Text"] as const;

export const CrossModalAttentionMatrix: React.FC<{
  matrix: number[][];
}> = ({ matrix }) => {
  if (!matrix || matrix.length !== 3) {
    return null;
  }

  return (
    <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
      <div className="mb-2 text-xs font-semibold">3x3 Cross-Modal Self-Attention Matrix</div>
      <table className="w-full border-collapse text-center text-[11px]">
        <thead>
          <tr>
            <th className="p-1 text-left text-slate-500 font-medium">Query \ Key</th>
            {MODALITIES.map((m) => (
              <th key={m} className="p-1 font-medium text-slate-600 dark:text-slate-300">
                {m}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => (
            <tr key={MODALITIES[rIdx]}>
              <td className="p-1 text-left font-medium text-slate-700 dark:text-slate-200">
                {MODALITIES[rIdx]}
              </td>
              {row.slice(0, 3).map((val, cIdx) => {
                const clamped = Math.max(0, Math.min(1, val));
                return (
                  <td
                    key={cIdx}
                    className="border border-slate-200 dark:border-slate-800 p-1.5 font-mono"
                    style={{ backgroundColor: `rgba(14, 165, 233, ${0.08 + clamped * 0.65})` }}
                  >
                    {(clamped * 100).toFixed(0)}%
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
