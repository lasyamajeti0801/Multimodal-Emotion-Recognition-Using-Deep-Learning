import React, { useEffect, useRef, useState } from "react";
import { Camera, Play, Save, Square, Wifi, WifiOff } from "lucide-react";
import { api } from "../api/client";
import { ProbabilityChart } from "../components/ProbabilityChart";
import { EmotionBadge, EmptyState, ErrorBanner, SectionCard } from "../components/ui";
import type { FacialPredictionResponse, MultimodalPredictionResponse } from "../types/emotion";

export const RealtimePage: React.FC<{ onDataMutated: () => void }> = ({ onDataMutated }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [companionText, setCompanionText] = useState("");
  const [latest, setLatest] = useState<FacialPredictionResponse | MultimodalPredictionResponse | null>(
    null
  );
  const [error, setError] = useState<string | null>(null);

  const stopStream = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setStreaming(false);
    setWsConnected(false);
  };

  useEffect(() => () => stopStream(), []);

  const sendFrame = (saveHistory = false) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ws = wsRef.current;
    if (!video || !canvas || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (video.videoWidth === 0) return;

    canvas.width = 256;
    canvas.height = 192;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, 256, 192);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.8);

    ws.send(
      JSON.stringify({
        image_base64: dataUrl,
        text: companionText.trim() || undefined,
        strategy: "attention",
        include_xai: true,
        save_history: saveHistory,
      })
    );
    if (saveHistory) onDataMutated();
  };

  const startStream = async () => {
    setError(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      streamRef.current = media;
      if (videoRef.current) {
        videoRef.current.srcObject = media;
        await videoRef.current.play();
      }

      const ws = new WebSocket(api.getRealtimeWsUrl());
      wsRef.current = ws;
      ws.onopen = () => {
        setWsConnected(true);
        setStreaming(true);
        timerRef.current = window.setInterval(() => sendFrame(false), 650);
      };
      ws.onmessage = (evt) => {
        try {
          const parsed = JSON.parse(evt.data);
          if (parsed.ok) {
            setLatest(parsed.data);
          } else if (parsed.error) {
            setError(parsed.error);
          }
        } catch {
          // ignore malformed frame
        }
      };
      ws.onerror = () => setError("WebSocket connection failed. Ensure FastAPI backend is running.");
      ws.onclose = () => setWsConnected(false);
    } catch (err) {
      setError(
        err instanceof Error
          ? `Camera/WebSocket error: ${err.message}`
          : "Unable to access webcam."
      );
      stopStream();
    }
  };

  const gradcam =
    latest && latest.modality === "facial"
      ? latest.gradcam_overlay
      : latest?.unimodal_outputs?.facial?.gradcam_overlay;

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <SectionCard
          title="Live Webcam WebSocket Stream"
          subtitle="Real-time frame inference via /api/v1/ws/realtime"
          action={
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                wsConnected
                  ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                  : "bg-slate-200/70 dark:bg-slate-800 text-slate-500"
              }`}
            >
              {wsConnected ? <Wifi className="h-3.5 w-3.5" /> : <WifiOff className="h-3.5 w-3.5" />}
              {wsConnected ? "Connected" : "Idle"}
            </span>
          }
        >
          <div className="relative aspect-video overflow-hidden rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-950 flex items-center justify-center">
            <video ref={videoRef} muted playsInline className="h-full w-full object-cover" />
            {!streaming && (
              <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-400">
                <Camera className="h-9 w-9 mb-2 opacity-60" />
                <span className="text-xs">Click Start Real-Time Stream to activate webcam</span>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" />

          <div className="mt-4 space-y-3">
            <div>
              <label className="block text-xs font-medium text-slate-600 dark:text-slate-300 mb-1">
                Optional Live Text Context (triggers real-time Facial + Text Multimodal Fusion)
              </label>
              <input
                type="text"
                value={companionText}
                onChange={(e) => setCompanionText(e.target.value)}
                placeholder="e.g., I am thrilled with how well this experiment worked!"
                className="w-full rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 px-3 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-sky-500"
              />
            </div>

            <div className="flex flex-wrap gap-2">
              {!streaming ? (
                <button
                  onClick={startStream}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-xs font-semibold text-white hover:bg-sky-500 transition"
                >
                  <Play className="h-3.5 w-3.5" /> Start Real-Time Stream
                </button>
              ) : (
                <>
                  <button
                    onClick={stopStream}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs font-semibold text-white hover:bg-rose-500 transition"
                  >
                    <Square className="h-3.5 w-3.5" /> Stop Stream
                  </button>
                  <button
                    onClick={() => sendFrame(true)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 dark:border-slate-700 px-3.5 py-2 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800 transition"
                  >
                    <Save className="h-3.5 w-3.5" /> Snapshot to History
                  </button>
                </>
              )}
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="Live Emotion Telemetry & Grad-CAM"
          subtitle="Streaming probability distribution and facial saliency map"
        >
          {latest ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <EmotionBadge emotion={latest.emotion} confidence={latest.confidence} />
                <span className="font-mono text-xs text-slate-500">
                  {latest.latency_ms} ms · {latest.modality}
                </span>
              </div>

              <ProbabilityChart probabilities={latest.probabilities} height={210} />

              {gradcam && (
                <div className="flex items-center gap-4 rounded-lg border border-slate-200 dark:border-slate-800 p-3">
                  <img
                    src={gradcam}
                    alt="Live Grad-CAM overlay"
                    className="h-24 w-24 rounded-md border border-slate-300 dark:border-slate-700 object-cover"
                  />
                  <div className="text-xs text-slate-600 dark:text-slate-300 space-y-1">
                    <div className="font-semibold">Live Grad-CAM Saliency</div>
                    <p className="text-slate-500 dark:text-slate-400">
                      Highlights convolutional spatial activations driving the current emotion
                      prediction.
                    </p>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <EmptyState
              title="Awaiting live stream frames"
              description="Start the webcam stream to receive continuous WebSocket emotion predictions and Grad-CAM heatmaps."
            />
          )}
        </SectionCard>
      </div>
    </div>
  );
};
