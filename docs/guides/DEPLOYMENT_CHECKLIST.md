# Deployment Pre-Flight Checklist

Use this checklist before deploying the Multimodal Emotion Recognition platform via Docker Compose or standalone ASGI servers.

## 1. Environment & Database
- Copy `.env.example` to `.env` and configure `DATABASE_URL` (PostgreSQL `postgresql+psycopg://...` or local SQLite).
- Apply schema migrations cleanly before boot:
  ```bash
  alembic -c backend/alembic.ini upgrade head
  ```

## 2. Checkpoints & Benchmark Artifacts
- Confirm model weights exist in `ml/checkpoints/` (`facial_se_cnn.pt`, `speech_cnn_bilstm.pt`, `text_bigru_attn.pt`, `fusion_feature_concat.pt`, `fusion_gated_attention.pt`).
- Confirm benchmark metrics exist at `experiments/results/benchmark_summary.json` so `/api/v1/analytics/benchmarks` serves real evaluation artifacts.

## 3. Container & API Verification
- Build and launch stack:
  ```bash
  docker compose up --build -d
  ```
- Verify backend liveness: `GET /api/v1/health` returns `"status": "ok"` and `"database_connected": true`.
- Verify frontend proxy routing in `docker/nginx.conf` proxies `/api/*` and `/api/v1/ws/realtime` correctly to the FastAPI container.
