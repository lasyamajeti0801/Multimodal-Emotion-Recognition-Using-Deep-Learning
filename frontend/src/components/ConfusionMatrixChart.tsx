import React from "react";
import { EMOTION_LABELS } from "../types/emotion";

export const ConfusionMatrixChart: React.FC<{
  matrix: number[][];
}> = ({ matrix }) => {
  const flatMax = Math.max(1, ...matrix.flat());

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-center text-xs">
        <thead>
          <tr>
            <th className="p-1.5 text-left font-medium text-slate-500 dark:text-slate-400">
              True \ Pred
            </th>
            {EMOTION_LABELS.map((lbl) => (
              <th
                key={lbl}
                className="p-1.5 font-medium capitalize text-slate-600 dark:text-slate-300"
              >
                {lbl.slice(0, 4)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rIdx) => (
            <tr key={EMOTION_LABELS[rIdx]}>
              <td className="p-1.5 text-left font-medium capitalize text-slate-700 dark:text-slate-200">
                {EMOTION_LABELS[rIdx]}
              </td>
              {row.map((val, cIdx) => {
                const ratio = val / flatMax;
                const isDiag = rIdx === cIdx;
                const bg = isDiag
                  ? `rgba(14, 165, 233, ${0.12 + ratio * 0.72})`
                  : val > 0
                  ? `rgba(239, 68, 68, ${0.10 + ratio * 0.55})`
                  : "transparent";
                return (
                  <td
                    key={cIdx}
                    className="border border-slate-200 dark:border-slate-800 p-2 font-mono text-[11px]"
                    style={{ backgroundColor: bg }}
                  >
                    {val}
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
