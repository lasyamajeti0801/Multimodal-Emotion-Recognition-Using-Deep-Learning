export type EmotionLabel =
  | "angry"
  | "disgust"
  | "fear"
  | "happy"
  | "neutral"
  | "sad"
  | "surprise";

export const EMOTION_LABELS: EmotionLabel[] = [
  "angry",
  "disgust",
  "fear",
  "happy",
  "neutral",
  "sad",
  "surprise",
];

export const EMOTION_COLORS: Record<EmotionLabel, string> = {
  angry: "#ef4444",
  disgust: "#84cc16",
  fear: "#a855f7",
  happy: "#f59e0b",
  neutral: "#64748b",
  sad: "#3b82f6",
  surprise: "#06b6d4",
};

export interface HealthStatus {
  status: string;
  app_name: string;
  version: string;
  database_connected: boolean;
  checkpoints: Record<string, boolean>;
  emotion_labels: EmotionLabel[];
  benchmarks_available: boolean;
  extra: Record<string, string>;
}

export interface FacialPredictionResponse {
  modality: "facial";
  emotion: EmotionLabel;
  confidence: number;
  probabilities: Record<EmotionLabel, number>;
  face_detected: boolean;
  face_box: { x: number; y: number; width: number; height: number } | null;
  gradcam_overlay: string | null;
  facial_geometry?: {
    eyes_detected: number;
    smile_detected: boolean;
    brow_contrast: number;
    mouth_openness_proxy: number;
    upper_lower_energy_ratio: number;
    facial_symmetry_score: number;
  } | null;
  model_name: string;
  checkpoint_loaded: boolean;
  latency_ms: number;
  record_id?: number;
}

export interface SpeechPredictionResponse {
  modality: "speech";
  emotion: EmotionLabel;
  confidence: number;
  probabilities: Record<EmotionLabel, number>;
  acoustic_summary: Record<string, number>;
  mel_preview: number[][];
  waveform_preview: number[];
  temporal_attention: number[];
  feature_importance: Record<string, number>;
  model_name: string;
  checkpoint_loaded: boolean;
  latency_ms: number;
  record_id?: number;
}

export interface TextPredictionResponse {
  modality: "text";
  emotion: EmotionLabel;
  confidence: number;
  probabilities: Record<EmotionLabel, number>;
  tokens: string[];
  token_attributions: { token: string; weight: number }[];
  model_name: string;
  checkpoint_loaded: boolean;
  latency_ms: number;
  record_id?: number;
}

export interface MultimodalPredictionResponse {
  modality: "multimodal";
  emotion: EmotionLabel;
  confidence: number;
  probabilities: Record<EmotionLabel, number>;
  active_modalities: string[];
  missing_modalities: string[];
  fusion_strategy: string;
  modality_weights: Record<string, number>;
  shapley_values?: Record<string, number>;
  shapley_shares?: Record<string, number>;
  cross_modal_attention: number[][];
  uncertainty_entropy: number;
  confidence_tier: string;
  explanation_summary: string;
  strategy_comparison: Record<
    string,
    {
      emotion: EmotionLabel;
      confidence: number;
      probabilities: Record<EmotionLabel, number>;
    }
  >;
  unimodal_outputs: {
    facial?: FacialPredictionResponse;
    speech?: SpeechPredictionResponse;
    text?: TextPredictionResponse;
  };
  checkpoint_loaded: boolean;
  latency_ms: number;
  record_id?: number;
}

export interface OverviewAnalytics {
  total_predictions: number;
  average_confidence: number | null;
  average_latency_ms: number | null;
  emotion_distribution: { emotion: EmotionLabel; count: number; color: string }[];
  modality_breakdown: { modality: string; count: number }[];
  recent_predictions: {
    id: number;
    created_at: string;
    modality: string;
    predicted_emotion: EmotionLabel;
    confidence: number;
    latency_ms: number;
    source_type: string;
  }[];
}

export interface ClassificationMetrics {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  ece: number;
  brier_score: number;
  roc_auc_macro: number | null;
  per_class: Record<
    string,
    { precision: number; recall: number; f1: number; support: number; roc_auc: number }
  >;
  confusion_matrix: number[][];
  roc_curves: Record<string, { fpr: number[]; tpr: number[]; auc: number[] }>;
  support_total: number;
}

export interface BenchmarkResponse {
  available: boolean;
  message?: string;
  generated_at_utc?: string;
  seed?: number;
  controlled_multimodal_split?: {
    dataset_name: string;
    total_samples: number;
    train_samples: number;
    val_samples: number;
    test_samples: number;
    models: Record<
      string,
      {
        model_name: string;
        train_seconds?: number;
        temperature?: number;
        metrics: ClassificationMetrics;
        training_history?: {
          epoch: number;
          train_loss: number;
          val_accuracy: number;
          val_macro_f1: number;
        }[];
      }
    >;
    missing_modality_ablation: Record<
      string,
      {
        accuracy: number;
        macro_f1: number;
        roc_auc_macro: number | null;
        ece: number;
        mean_modality_weights: Record<string, number>;
      }
    >;
    confidence_rejection_curve: {
      threshold: number;
      coverage: number;
      selective_accuracy: number;
      retained_samples: number;
    }[];
  };
  public_dataset_benchmarks?: Record<string, any>;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  modality: string;
  fusion_strategy: string | null;
  predicted_emotion: EmotionLabel;
  confidence: number;
  uncertainty_entropy: number | null;
  confidence_tier: string | null;
  probabilities: Record<string, number>;
  active_modalities: string[];
  modality_weights: Record<string, number> | null;
  xai_summary: string | null;
  input_summary: string | null;
  latency_ms: number;
  source_type: string;
}

export interface DatasetInfo {
  key: string;
  name: string;
  modalities: string[];
  license_info: string;
  source_url: string;
  expected_classes: number;
  citation_note: string;
  splitting_strategy: string;
  is_present_locally: boolean;
  local_file_count: number;
}

export interface ExperimentRunItem {
  id: number;
  created_at: string;
  run_name: string;
  dataset_name: string;
  model_name: string;
  accuracy: number;
  macro_f1: number;
  roc_auc: number | null;
  ece: number | null;
}
