import type {
  BenchmarkResponse,
  DatasetInfo,
  ExperimentRunItem,
  FacialPredictionResponse,
  HealthStatus,
  HistoryItem,
  MultimodalPredictionResponse,
  OverviewAnalytics,
  SpeechPredictionResponse,
  TextPredictionResponse,
} from "../types/emotion";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "/api/v1";

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        message = String(errBody.detail);
      }
    } catch {
      // ignore JSON parse failure
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: async (): Promise<HealthStatus> => {
    const res = await fetch(`${API_BASE}/health`);
    return parseResponse<HealthStatus>(res);
  },

  getDatasets: async (): Promise<{ datasets: DatasetInfo[] }> => {
    const res = await fetch(`${API_BASE}/datasets`);
    return parseResponse<{ datasets: DatasetInfo[] }>(res);
  },

  getOverviewAnalytics: async (): Promise<OverviewAnalytics> => {
    const res = await fetch(`${API_BASE}/analytics/overview`);
    return parseResponse<OverviewAnalytics>(res);
  },

  getBenchmarks: async (): Promise<BenchmarkResponse> => {
    const res = await fetch(`${API_BASE}/analytics/benchmarks`);
    return parseResponse<BenchmarkResponse>(res);
  },

  getExperiments: async (): Promise<{ total: number; runs: ExperimentRunItem[] }> => {
    const res = await fetch(`${API_BASE}/analytics/experiments`);
    return parseResponse<{ total: number; runs: ExperimentRunItem[] }>(res);
  },

  predictFacial: async (file: File, sourceType = "upload"): Promise<FacialPredictionResponse> => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("include_xai", "true");
    fd.append("save_history", "true");
    fd.append("source_type", sourceType);
    const res = await fetch(`${API_BASE}/predict/facial`, { method: "POST", body: fd });
    return parseResponse<FacialPredictionResponse>(res);
  },

  predictSpeech: async (file: Blob, filename = "audio.wav", sourceType = "upload"): Promise<SpeechPredictionResponse> => {
    const fd = new FormData();
    fd.append("file", file, filename);
    fd.append("include_xai", "true");
    fd.append("save_history", "true");
    fd.append("source_type", sourceType);
    const res = await fetch(`${API_BASE}/predict/speech`, { method: "POST", body: fd });
    return parseResponse<SpeechPredictionResponse>(res);
  },

  predictText: async (
    text: string,
    xaiMethod: "attention" | "occlusion" = "attention"
  ): Promise<TextPredictionResponse> => {
    const res = await fetch(`${API_BASE}/predict/text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        include_xai: true,
        xai_method: xaiMethod,
        save_history: true,
      }),
    });
    return parseResponse<TextPredictionResponse>(res);
  },

  predictMultimodal: async (params: {
    image?: File | null;
    audio?: Blob | null;
    text?: string;
    strategy: "attention" | "feature" | "decision";
  }): Promise<MultimodalPredictionResponse> => {
    const fd = new FormData();
    if (params.image) {
      fd.append("image", params.image);
    }
    if (params.audio) {
      fd.append("audio", params.audio, "multimodal_audio.wav");
    }
    if (params.text && params.text.trim()) {
      fd.append("text", params.text.trim());
    }
    fd.append("strategy", params.strategy);
    fd.append("include_xai", "true");
    fd.append("save_history", "true");

    const res = await fetch(`${API_BASE}/predict/multimodal`, { method: "POST", body: fd });
    return parseResponse<MultimodalPredictionResponse>(res);
  },

  getHistory: async (params?: { modality?: string; emotion?: string; limit?: number }): Promise<{
    total: number;
    items: HistoryItem[];
  }> => {
    const qs = new URLSearchParams();
    if (params?.modality) qs.set("modality", params.modality);
    if (params?.emotion) qs.set("emotion", params.emotion);
    if (params?.limit) qs.set("limit", String(params.limit));
    const res = await fetch(`${API_BASE}/history?${qs.toString()}`);
    return parseResponse<{ total: number; items: HistoryItem[] }>(res);
  },

  deleteHistoryItem: async (id: number): Promise<void> => {
    const res = await fetch(`${API_BASE}/history/${id}`, { method: "DELETE" });
    await parseResponse(res);
  },

  exportHistoryUrl: (format: "json" | "csv"): string => `${API_BASE}/history/export?format=${format}`,

  getRealtimeWsUrl: (): string => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${API_BASE}/ws/realtime`;
  },
};
