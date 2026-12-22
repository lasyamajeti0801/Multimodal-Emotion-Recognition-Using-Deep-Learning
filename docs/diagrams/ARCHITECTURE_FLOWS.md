# Architecture Sequence & Data Flows

## 1. Multimodal Inference & Shapley XAI Flow

```mermaid
sequenceDiagram
    participant UI as React Multimodal Studio
    participant API as FastAPI /predict/multimodal
    participant FAC as FacialSEResNet
    participant SPC as SpeechCNNBiLSTM
    participant TXT as TextBiGRUAttention
    participant FUS as GatedAttentionFusionNet
    participant DB as SQLAlchemy DB

    UI->>API: POST image?, audio?, text?, strategy
    par Active Modality Encoders
        API->>FAC: extract 128-d emb + Grad-CAM + geometry
        API->>SPC: extract 115-ch Librosa + 128-d emb + saliency
        API->>TXT: clean tokens + 128-d emb + attention/occlusion
    end
    API->>FUS: Masked Cross-Modal Attention + Reliability Gate
    FUS-->>API: Fused probabilities + 8-coalition Shapley shares
    API->>DB: Persist PredictionRecord
    API-->>UI: JSON response with XAI & strategy comparison
```

## 2. Real-Time WebSocket Streaming Flow

```mermaid
sequenceDiagram
    participant Cam as Browser Webcam + Text Input
    participant WS as FastAPI /ws/realtime
    participant SVC as MultimodalFusionPredictor

    Cam->>WS: JSON { image_base64, text?, strategy }
    WS->>SVC: Decode JPEG + run Facial or Multimodal inference
    SVC-->>WS: Emotion, probabilities, Grad-CAM overlay, latency_ms
    WS-->>Cam: JSON { ok: true, data: ... }
```
