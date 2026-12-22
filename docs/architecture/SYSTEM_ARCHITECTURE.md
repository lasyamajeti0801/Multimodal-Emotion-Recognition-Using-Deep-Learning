# System Architecture

## 1. High-Level Modular Design

```mermaid
flowchart LR
    UI["React + TS + Vite Dashboard"] -->|"REST JSON / Multipart"| API["FastAPI API v1"]
    UI -->|"WebSocket Frames & Text"| WS["/api/v1/ws/realtime"]
    API --> SVC["Inference & Analytics Services"]
    WS --> SVC
    SVC --> MM["MultimodalFusionPredictor"]
    MM --> FAC["FacialSEResNet + OpenCV + Grad-CAM"]
    MM --> SPC["SpeechCNNBiLSTM + Librosa"]
    MM --> TXT["TextBiGRUAttention / HF Transformer"]
    MM --> FUS["Gated Attention / Feature / Decision Fusion"]
    SVC --> DB[("PostgreSQL / SQLite via SQLAlchemy 2.0 + Alembic")]
    EXP["experiments/run_benchmarks.py"] -->|"Trained Checkpoints & Metrics JSON"| SVC
```

## 2. Directory Responsibilities

- `ml/`: Pure ML models, feature extraction, Grad-CAM / token / acoustic XAI, fusion heads, calibration, and training loops. Zero web framework coupling.
- `datasets/`: Registry, license manifest, loaders (FER-2013, RAVDESS, CREMA-D, MELD, GoEmotions), leakage-free speaker/dialogue-grouped splitters, integrity validators, and deterministic augmentations.
- `experiments/`: Reproducible training and evaluation runners (`run_benchmarks.py`), exporting real JSON metrics (`experiments/results/benchmark_summary.json`).
- `backend/`: FastAPI application factory, Pydantic v2 contracts, SQLAlchemy 2.0 ORM, Alembic migrations, WebSocket streaming handler, and analytics/history services.
- `frontend/`: React 18 + TypeScript + Vite + Tailwind CSS + Recharts + Lucide React research dashboard.
- `tests/`: Pytest unit, ML pipeline, API, WebSocket, and DB integration tests; Vitest + React Testing Library frontend tests; Playwright E2E tests.
- `docker/`: Multi-stage backend and frontend Dockerfiles + Nginx reverse proxy configuration.

## 3. Canonical Emotion Taxonomy

All five supported datasets map deterministically to a unified 7-class Ekman label space:

`["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]`

## 4. Database Schema (`backend/alembic/versions/0001_initial_schema.py`)

- **`prediction_records`**: Stores every persisted inference event (`modality`, `fusion_strategy`, `predicted_emotion`, `confidence`, `uncertainty_entropy`, `confidence_tier`, `probabilities_json`, `active_modalities_json`, `modality_weights_json`, `xai_summary`, `input_summary`, `latency_ms`, `source_type`, `created_at`).
- **`experiment_runs`**: Tracks benchmark evaluation runs (`run_name`, `dataset_name`, `model_name`, `accuracy`, `macro_f1`, `roc_auc`, `ece`, `metrics_json`).

## 5. REST & WebSocket API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service liveness, DB connectivity, checkpoint readiness, device info |
| `GET` | `/api/v1/datasets` | Registered public datasets and local disk availability |
| `POST` | `/api/v1/predict/facial` | Image upload -> face detection, 7-class probabilities, Grad-CAM overlay |
| `POST` | `/api/v1/predict/speech` | Audio upload -> MFCC/Mel/F0 extraction, spectrogram preview, feature saliency |
| `POST` | `/api/v1/predict/text` | JSON text -> NLP preprocessing, token-level attention attributions |
| `POST` | `/api/v1/predict/multimodal` | Any subset of image/audio/text + strategy (`attention`, `feature`, `decision`) |
| `WS` | `/api/v1/ws/realtime` | Real-time webcam frame (+ optional text/audio) streaming inference |
| `GET` | `/api/v1/analytics/overview` | Live prediction counts, emotion distribution, latency, recent logs |
| `GET` | `/api/v1/analytics/benchmarks` | Real exported evaluation metrics, confusion matrices, ROC curves, ablations |
| `GET` | `/api/v1/history` | Filterable paginated prediction history |
| `GET` | `/api/v1/history/export` | Download prediction history as CSV or JSON |
| `DELETE` | `/api/v1/history/{record_id}` | Delete a specific prediction record |
