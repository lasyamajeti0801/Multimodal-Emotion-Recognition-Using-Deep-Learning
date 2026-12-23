# Changelog

All notable releases and engineering milestones for **Multimodal Emotion Recognition Using Deep Learning**.

## [1.1.0] - 2026-12-22
### Added
- Interpretability suite: facial action-region/symmetry geometry (`ml/facial/landmarks.py`), exact 3-modality cooperative-game Shapley values (`ml/fusion/shapley_xai.py`), and leave-one-out token occlusion (`ml/text/occlusion_xai.py`).
- Statistical & ablation tooling: speech channel ablation (`experiments/run_speech_ablation.py`), facial CLAHE ablation (`experiments/run_facial_ablation.py`), paired bootstrap 95% CIs, exact McNemar significance testing, matplotlib figure generation, and automated confusion-matrix error analysis (`docs/research/ERROR_ANALYSIS.md`).
- Backend & DB hardening: `PredictionRepository` and `ExperimentRunRepository`, `/api/v1/analytics/experiments`, structured logging & `X-Request-ID` middleware, and strict Pydantic v2 analytics contracts.
- Frontend enhancements: `CrossModalAttentionMatrix`, facial geometry card, Attention vs. Occlusion XAI toggle, persisted Experiment Runs table, `localStorage` theme persistence, `React.lazy` route splitting, and full Vitest component/page test suites.

## [1.0.0] - 2026-12-22
### Added
- Core unimodal pipelines (`FacialSEResNet`, `SpeechCNNBiLSTM`, `TextBiGRUAttention` / HF Transformer wrapper) and `GatedAttentionFusionNet` trained with Modality-Dropout + Temperature Scaling.
- Dataset registry & loaders for FER-2013, RAVDESS, CREMA-D, MELD, and GoEmotions with leakage-free grouped splits and SHA-256 deduplication.
- FastAPI REST + `/api/v1/ws/realtime` WebSocket backend, SQLAlchemy 2.0 + Alembic migrations, React + TypeScript + Vite + Tailwind + Recharts dashboard, and Docker Compose deployment manifests.
