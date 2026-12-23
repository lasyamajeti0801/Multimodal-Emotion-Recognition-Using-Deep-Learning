import React, { useState } from "react";
import { Sparkles, Upload } from "lucide-react";
import { api } from "../api/client";
import { ProbabilityChart } from "../components/ProbabilityChart";
import { EmotionBadge, EmptyState, ErrorBanner, LoadingState, SectionCard } from "../components/ui";
import type { FacialPredictionResponse } from "../types/emotion";

export const FacialPage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<FacialPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setError(null);
    setLoading(true);
    setPreviewUrl(URL.createObjectURL(file));
    try {
      const res = await api.predictFacial(file, "image_upload");
      setResult(res);
      onDataMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Facial inference failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Facial Image Input & Detection"
          subtitle="OpenCV Haar Cascade ROI alignment + FacialSEResNet"
        >
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-300 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/50 p-6 text-center hover:border-sky-500 transition">
            <Upload className="h-7 w-7 text-sky-500" />
            <span className="mt-2 text-xs font-semibold text-slate-700 dark:text-slate-200">
              Upload Facial Image (PNG, JPG, WebP)
            </span>
            <span className="mt-1 text-[11px] text-slate-500">
              Automatically crops detected face or centered 48x48 patch with CLAHE normalization
            </span>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
              }}
            />
          </label>

          {previewUrl && (
            <div className="mt-4 grid grid-cols-2 gap-4">
              <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5 text-center">
                <div className="mb-1.5 text-[11px] font-medium text-slate-500">Input Image</div>
                <img
                  src={previewUrl}
                  alt="Uploaded face"
                  className="mx-auto max-h-48 rounded object-contain"
                />
              </div>
              {result?.gradcam_overlay && (
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-2.5 text-center">
                  <div className="mb-1.5 flex items-center justify-center gap-1 text-[11px] font-medium text-slate-500">
                    <Sparkles className="h-3 w-3 text-amber-500" /> Grad-CAM Saliency
                  </div>
                  <img
                    src={result.gradcam_overlay}
                    alt="Grad-CAM facial saliency"
                    className="mx-auto max-h-48 rounded object-contain"
                  />
                </div>
              )}
            </div>
          )}
        </SectionCard>

        <SectionCard
          title="Facial Emotion Classification"
          subtitle="7-class Ekman probability distribution and metadata"
        >
          {loading ? (
            <LoadingState label="Running face detection and Grad-CAM..." />
          ) : result ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <EmotionBadge emotion={result.emotion} confidence={result.confidence} />
                <span className="font-mono text-xs text-slate-500">{result.latency_ms} ms</span>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="rounded-lg bg-slate-50 dark:bg-slate-950 p-2.5 border border-slate-200 dark:border-slate-800">
                  <div className="text-slate-500">Face Detector</div>
                  <div className="mt-0.5 font-medium">
                    {result.face_detected ? "Frontal Face Detected" : "Centered ROI Fallback"}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 dark:bg-slate-950 p-2.5 border border-slate-200 dark:border-slate-800">
                  <div className="text-slate-500">Model Architecture</div>
                  <div className="mt-0.5 font-medium">{result.model_name}</div>
                </div>
              </div>

              <ProbabilityChart probabilities={result.probabilities} />

              {result.facial_geometry && (
                <div className="rounded-lg border border-slate-200 dark:border-slate-800 p-3">
                  <div className="mb-2 text-xs font-semibold">
                    Facial Action-Region & Symmetry Descriptors
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px]">
                    <div className="rounded bg-slate-50 dark:bg-slate-950 p-2">
                      <div className="text-slate-500">Symmetry Score</div>
                      <div className="font-mono font-semibold">
                        {(result.facial_geometry.facial_symmetry_score * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded bg-slate-50 dark:bg-slate-950 p-2">
                      <div className="text-slate-500">Eyes / Smile</div>
                      <div className="font-mono font-semibold">
                        {result.facial_geometry.eyes_detected} eyes ·{" "}
                        {result.facial_geometry.smile_detected ? "Smile" : "Neutral"}
                      </div>
                    </div>
                    <div className="rounded bg-slate-50 dark:bg-slate-950 p-2">
                      <div className="text-slate-500">Brow Contrast</div>
                      <div className="font-mono font-semibold">
                        {result.facial_geometry.brow_contrast.toFixed(3)}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <EmptyState
              title="No facial image analyzed yet"
              description="Upload a portrait or expression photo on the left to inspect bounding detection, Grad-CAM heatmaps, and probabilities."
            />
          )}
        </SectionCard>
      </div>
    </div>
  );
};
