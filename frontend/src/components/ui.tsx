import React from "react";
import { AlertCircle, Inbox, Loader2 } from "lucide-react";
import { EMOTION_COLORS, type EmotionLabel } from "../types/emotion";

export const StatCard: React.FC<{
  label: string;
  value: string | number;
  sub?: string;
  icon?: React.ReactNode;
}> = ({ label, value, sub, icon }) => (
  <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm">
    <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
      <span>{label}</span>
      {icon}
    </div>
    <div className="mt-2 text-2xl font-semibold tracking-tight text-slate-900 dark:text-slate-50">
      {value}
    </div>
    {sub && <div className="mt-1 text-xs text-slate-500 dark:text-slate-400">{sub}</div>}
  </div>
);

export const SectionCard: React.FC<{
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}> = ({ title, subtitle, action, children, className = "" }) => (
  <section
    className={`rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 shadow-sm ${className}`}
  >
    <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
      <div>
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">{title}</h3>
        {subtitle && (
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
        )}
      </div>
      {action}
    </div>
    {children}
  </section>
);

export const EmotionBadge: React.FC<{ emotion: EmotionLabel | string; confidence?: number }> = ({
  emotion,
  confidence,
}) => {
  const color = EMOTION_COLORS[emotion as EmotionLabel] ?? "#64748b";
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold capitalize"
      style={{ backgroundColor: `${color}1f`, color, border: `1px solid ${color}40` }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: color }} />
      {emotion}
      {confidence !== undefined && (
        <span className="font-mono text-[11px] opacity-85">{(confidence * 100).toFixed(1)}%</span>
      )}
    </span>
  );
};

export const LoadingState: React.FC<{ label?: string }> = ({ label = "Loading..." }) => (
  <div className="flex items-center justify-center gap-2 py-10 text-sm text-slate-500 dark:text-slate-400">
    <Loader2 className="h-4 w-4 animate-spin" />
    <span>{label}</span>
  </div>
);

export const EmptyState: React.FC<{ title: string; description: string }> = ({
  title,
  description,
}) => (
  <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 dark:border-slate-700 py-10 px-4 text-center">
    <Inbox className="h-7 w-7 text-slate-400" />
    <p className="mt-2 text-sm font-medium text-slate-700 dark:text-slate-200">{title}</p>
    <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">{description}</p>
  </div>
);

export const ErrorBanner: React.FC<{ message: string }> = ({ message }) => (
  <div className="flex items-start gap-2 rounded-lg border border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/40 px-3.5 py-2.5 text-xs text-red-700 dark:text-red-300">
    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
    <span>{message}</span>
  </div>
);
