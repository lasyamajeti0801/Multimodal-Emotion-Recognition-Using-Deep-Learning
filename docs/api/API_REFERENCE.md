# REST & WebSocket API Reference

Base URL: `http://localhost:8000/api/v1`  
Interactive OpenAPI Docs: `http://localhost:8000/docs`

---

## 1. System & Dataset Endpoints

### `GET /api/v1/health`
Returns service health, database connectivity, trained checkpoint readiness (`facial`, `speech`, `text`, `fusion_attention`), canonical emotion labels, and runtime device.

### `GET /api/v1/datasets`
Returns metadata, licenses, splitting protocols, and local disk availability for FER-2013, RAVDESS, CREMA-D, MELD, and GoEmotions.

---

## 2. Inference Endpoints

### `POST /api/v1/predict/facial`
- **Content-Type:** `multipart/form-data`
- **Fields:** `file` (PNG/JPEG/WebP), `include_xai` (bool, default `true`), `save_history` (bool, default `true`), `source_type` (str)
- **Returns:** `emotion`, `confidence`, 7-class `probabilities`, `face_detected`, `face_box`, base64 `gradcam_overlay`, `facial_geometry` (eye/smile flags, brow contrast, symmetry score), `latency_ms`, and optional `record_id`.

### `POST /api/v1/predict/speech`
- **Content-Type:** `multipart/form-data`
- **Fields:** `file` (WAV/FLAC/OGG/MP3), `include_xai` (bool), `save_history` (bool), `source_type` (str)
- **Returns:** `emotion`, `confidence`, `probabilities`, `acoustic_summary` (`mean_pitch_hz`, `pitch_std_hz`, `rms_energy_mean`, `zcr_mean`, `spectral_centroid_hz`, `mfcc_1_mean`), `mel_preview` (24x32), `waveform_preview` (64 points), `temporal_attention`, and `feature_importance`.

### `POST /api/v1/predict/text`
- **Content-Type:** `application/json`
- **Body:** `{ "text": "...", "include_xai": true, "xai_method": "attention" | "occlusion", "save_history": true }`
- **Returns:** `emotion`, `confidence`, `probabilities`, `tokens`, `token_attributions`, `model_name`, `latency_ms`.

### `POST /api/v1/predict/multimodal`
- **Content-Type:** `multipart/form-data`
- **Fields:** Any non-empty subset of `image` (file), `audio` (file), `text` (string), plus `strategy` (`"attention" | "feature" | "decision"`).
- **Returns:** Fused `emotion`, `confidence`, `probabilities`, `active_modalities`, `missing_modalities`, `modality_weights`, `cross_modal_attention` (3x3 matrix), `uncertainty_entropy`, `confidence_tier`, `explanation_summary`, `strategy_comparison`, and `unimodal_outputs`.

---

## 3. Real-Time WebSocket Streaming

### `WS /api/v1/ws/realtime`
**Client Payload (JSON):**
```json
{
  "image_base64": "data:image/jpeg;base64,...",
  "audio_base64": null,
  "text": "Optional companion transcript",
  "strategy": "attention",
  "include_xai": true,
  "save_history": false
}
```
**Server Response (JSON):** `{ "ok": true, "data": { ... } }` or `{ "ok": false, "error": "..." }`.

---

## 4. Analytics & History Endpoints

- `GET /api/v1/analytics/overview` — Live database prediction counts, mean confidence, mean latency, emotion distribution, and recent logs.
- `GET /api/v1/analytics/benchmarks` — Real exported evaluation metrics (`experiments/results/benchmark_summary.json`).
- `GET /api/v1/analytics/experiments` — Synchronizes `benchmark_summary.json` runs into the `experiment_runs` SQLAlchemy table and lists persisted experiment evaluations.
- `GET /api/v1/history?modality=&emotion=&limit=50&offset=0` — Paginated prediction audit log.
- `GET /api/v1/history/export?format=csv|json` — Download history export.
- `DELETE /api/v1/history/{record_id}` — Remove a stored record.
