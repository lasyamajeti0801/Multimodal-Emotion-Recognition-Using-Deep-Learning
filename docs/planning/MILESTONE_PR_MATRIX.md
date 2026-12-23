# Milestone & Branch-Based Collaboration Matrix

This repository organizes research, ML engineering, API, frontend, and deployment work across **10 structured GitHub Milestones**:

| Milestone | Scope | Primary Branch Prefixes |
|---|---|---|
| M1: Repository Bootstrap & Governance | Config, seeding, checkpoint & manifest hygiene | `feature/*`, `chore/*` |
| M2: Dataset Engineering & Validation | Public dataset loaders, balance, deduplication, leakage-free splits | `feature/*`, `test/*` |
| M3: Facial Emotion Recognition Pipeline | OpenCV ROI detection, SE-CNN, Grad-CAM, quality/geometry | `feature/*`, `test/*` |
| M4: Speech Emotion Recognition Pipeline | Acoustic extraction, CNN-BiLSTM, prosody, SNR diagnostics | `feature/*`, `test/*` |
| M5: Text Emotion Recognition Pipeline | Tokenization, BiGRU-Attn, HF wrapper, occlusion XAI | `feature/*`, `test/*` |
| M6: Multimodal Fusion & Explainable AI | Gated cross-modal attention, Shapley XAI, calibration & uncertainty | `feature/*`, `test/*` |
| M7: Backend API, WebSocket & Database | FastAPI endpoints, WebSocket streaming, SQLAlchemy, Alembic | `feature/*`, `refactor/*`, `test/*` |
| M8: Research Dashboard Frontend | React/TS/Tailwind UI pages, Recharts, Vitest & Playwright specs | `feature/*`, `fix/*`, `test/*` |
| M9: Verification, Experiments & Statistical Analysis | Ablations, McNemar/bootstrap tests, AURC, error analysis | `research/*`, `test/*` |
| M10: Containerization, Deployment & Academic Deliverables | Docker Compose, Nginx, troubleshooting, academic paper & report | `build/*`, `docs/*` |
