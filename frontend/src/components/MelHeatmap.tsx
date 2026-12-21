import React from "react";

export const MelHeatmap: React.FC<{
  melPreview: number[][];
  waveformPreview?: number[];
}> = ({ melPreview, waveformPreview }) => {
  const rows = melPreview.length;
  const cols = rows > 0 ? melPreview[0].length : 0;

  return (
    <div className="space-y-3">
      {waveformPreview && waveformPreview.length > 0 && (
        <div>
          <div className="mb-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Normalized Amplitude Envelope
          </div>
          <div className="flex h-12 items-end gap-[2px] rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 p-1.5">
            {waveformPreview.map((v, idx) => (
              <div
                key={idx}
                className="flex-1 rounded-sm bg-sky-500/80"
                style={{ height: `${Math.max(6, Math.round(v * 100))}%` }}
              />
            ))}
          </div>
        </div>
      )}

      {rows > 0 && cols > 0 && (
        <div>
          <div className="mb-1 text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Log-Mel Spectrogram ({rows} mel bands x {cols} frames)
          </div>
          <div
            className="grid gap-[1px] rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-900 p-1"
            style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
          >
            {melPreview
              .slice()
              .reverse()
              .flatMap((row, rIdx) =>
                row.map((val, cIdx) => {
                  const intensity = Math.max(0, Math.min(1, val));
                  const hue = Math.round(230 - intensity * 195);
                  const light = Math.round(14 + intensity * 52);
                  return (
                    <div
                      key={`${rIdx}-${cIdx}`}
                      className="h-2.5 w-full rounded-[1px]"
                      style={{ backgroundColor: `hsl(${hue}, 82%, ${light}%)` }}
                    />
                  );
                })
              )}
          </div>
        </div>
      )}
    </div>
  );
};
