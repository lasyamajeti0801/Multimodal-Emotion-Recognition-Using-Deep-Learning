# Multimodal Emotion Recognition Using Deep Learning

A research-oriented, full-stack Multimodal Emotion Recognition (MER) framework combining **Facial Expressions**, **Speech Signals**, and **Textual Semantics** with **Gated Cross-Modal Attention Fusion**, **Missing-Modality Robustness**, and **Explainable AI (XAI)**.

> **Project Status:** Phase 1 initialized — Repository audit, architecture blueprint, CI workflow, and 100-commit / 100-PR roadmap established in [REPOSITORY_AUDIT_AND_ROADMAP.md](docs/planning/REPOSITORY_AUDIT_AND_ROADMAP.md).

## Core Capabilities (Target Architecture)

- **Facial Emotion Recognition (`ml/facial`):** OpenCV face detection, PyTorch SE-CNN & TensorFlow baseline comparison, Grad-CAM spatial saliency, webcam & image upload.
- **Speech Emotion Recognition (`ml/speech`):** Librosa acoustic pipeline (MFCC, $\Delta$/$\Delta^2$, Mel-spectrogram, F0 pitch, ZCR, spectral contrast), CNN-BiLSTM with temporal attention, audio attribution.
- **Text Emotion Recognition (`ml/text`):** NLP preprocessing, Hugging Face Transformer encoder + CPU-trainable BiGRU-Attention model, token-level saliency.
- **Multimodal Fusion & XAI (`ml/fusion`):** Feature-level, Decision-level, and Gated Cross-Modal Attention Fusion with Modality-Dropout training for missing-modality robustness.
- **Research & Analytics Dashboard (`frontend/`):** React + TypeScript + Vite + Tailwind CSS + Recharts interactive UI backed by FastAPI, WebSockets, SQLAlchemy 2.0, Alembic, and PostgreSQL/SQLite.

## Documentation

- [Repository Audit, Architecture & 100-Commit/PR Plan](docs/planning/REPOSITORY_AUDIT_AND_ROADMAP.md)
