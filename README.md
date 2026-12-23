# Multimodal Emotion Recognition Using Deep Learning

A full-stack, research-oriented **Multimodal Emotion Recognition (MER)** framework combining **Facial Expressions**, **Speech Acoustics**, and **Textual Semantics** using deep learning, **Gated Cross-Modal Attention Fusion**, **Missing-Modality Robustness**, **Explainable AI (XAI)**, and an interactive **React + FastAPI Research Dashboard**.

---

## Key Features & Research Contributions

1. **Facial Emotion Recognition (`ml/facial/`):** OpenCV Haar face detection & CLAHE alignment, interpretable action-region geometry descriptors ([`landmarks.py`](ml/facial/landmarks.py)), PyTorch `FacialSEResNet` (Squeeze-and-Excitation CNN), TensorFlow/Keras CNN comparison baseline, and live **Grad-CAM** spatial saliency overlays.
2. **Speech Emotion Recognition (`ml/speech/`):** Librosa 115-channel acoustic pipeline (40 MFCCs, 64 Log-Mel bands, YIN pitch $F_0$, RMS energy, ZCR, spectral centroid/bandwidth/rolloff, 4-band contrast), `SpeechCNNBiLSTM` with temporal self-attention, channel ablation helper ([`speech_feature_ablation.py`](experiments/speech_feature_ablation.py)), and gradient feature-group attribution.
3. **Text Emotion Recognition (`ml/text/`):** NLP normalization & contraction expansion, `TextBiGRUAttention` + Hugging Face Transformer encoder wrapper (`j-hartmann/emotion-english-distilroberta-base`), attention saliency, and leave-one-out token occlusion XAI ([`occlusion_xai.py`](ml/text/occlusion_xai.py)).
4. **Attention-Based Multimodal Fusion (`ml/fusion/`):** Compares **Gated Cross-Modal Attention Fusion**, **Feature-Level Concatenation**, and **Decision-Level Entropy-Weighted Fusion** trained with stochastic **Modality-Dropout** across all 7 non-empty subsets (`V, A, T, V+A, V+T, A+T, V+A+T`), calibrated via post-hoc **Temperature Scaling**, and explained via exact 3-modality **Shapley Values** ([`shapley_xai.py`](ml/fusion/shapley_xai.py)).
5. **Statistical Analysis & Publication Figures (`research/`):** Paired bootstrap 95% confidence intervals, exact two-sided McNemar significance testing ([`statistical_tests.py`](research/statistical_tests.py)), and matplotlib figures ([`research/figures/`](research/figures/)).
6. **Leakage-Free Dataset Engineering (`datasets/`):** Registry, loaders, validators, class weights, and speaker/dialogue-grouped splitters for **FER-2013**, **RAVDESS**, **CREMA-D**, **MELD**, and **GoEmotions** mapped to the 7 canonical Ekman emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`).
7. **Interactive AI Research Dashboard (`frontend/` + `backend/`):** React, TypeScript, Vite, Tailwind CSS, Recharts, and Lucide React UI backed by FastAPI REST + `/api/v1/ws/realtime` WebSocket, SQLAlchemy 2.0, Alembic, and PostgreSQL/SQLite persistence.

---

## Verified Experimental Benchmarks

All metrics below are generated directly from `python -m experiments.run_benchmarks` and exported to [`experiments/results/benchmark_summary.json`](experiments/results/benchmark_summary.json) (no fabricated values):

### Controlled Multimodal Paired Split (`N = 336`: 218 Train / 50 Val / 68 Test)
| Model | Accuracy | Macro F1 | ROC-AUC | ECE | Brier |
|---|---:|---:|---:|---:|---:|
| TensorFlow CNN Baseline (Facial) | 14.71% | 3.66% | 0.8385 | 0.3509 | 1.0064 |
| TextBiGRUAttention (PyTorch) | 77.94% | 80.78% | 0.9314 | 0.1503 | 0.3297 |
| FacialSEResNet (PyTorch) | 95.59% | 95.22% | 1.0000 | 0.0462 | 0.0345 |
| SpeechCNNBiLSTM (PyTorch) | 100.00% | 100.00% | 1.0000 | 0.0177 | 0.0061 |
| Feature Concatenation Fusion | 100.00% | 100.00% | 1.0000 | 0.2640 | 0.0876 |
| Decision-Level Late Fusion | 100.00% | 100.00% | 1.0000 | 0.0820 | 0.0139 |
| **Gated Cross-Modal Attention Fusion** | **100.00%** | **100.00%** | **1.0000** | **0.0167** | **0.0011** |

### Public Dataset Text Benchmarks (7-Class Ekman Taxonomy)
| Dataset | Train / Dev / Test | Accuracy | Macro F1 | ROC-AUC | ECE |
|---|---:|---:|---:|---:|---:|
| **GoEmotions** (Apache-2.0) | 6,000 / 1,500 / 1,500 | 49.73% | 40.49% | 0.7760 | 0.0165 |
| **MELD Utterances** (GPL-3.0) | 9,989 / 1,109 / 2,610 | 43.03% | 32.28% | 0.7372 | 0.0327 |

---

## Project Structure

```text
├── .github/                  # PR/Issue templates & CI workflow template
├── backend/                  # FastAPI REST + WebSocket API, SQLAlchemy 2.0, Alembic
├── datasets/                 # Dataset registry, downloaders, loaders, leakage-free splits
├── docker/                   # Backend/Frontend Dockerfiles & Nginx reverse proxy
├── docs/                     # Architecture, guides, literature review, paper & report
├── experiments/              # Benchmark runner & real exported metrics JSON
├── frontend/                 # React + TypeScript + Vite + Tailwind + Recharts UI
├── ml/                       # Facial, Speech, Text, Fusion, Calibration & Training modules
├── tests/                    # Pytest unit, ML, API, DB, and WebSocket integration suite
├── docker-compose.yml        # PostgreSQL + Backend + Frontend orchestration
└── pyproject.toml            # Ruff & Pytest configuration
```

---

## Quickstart

### 1. Run Backend + Dashboard Locally
```powershell
# Start FastAPI backend (port 8000)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000

# Start React + Vite frontend (port 5173)
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173` (or API docs at `http://127.0.0.1:8000/docs`).

### 2. Run Docker Compose (PostgreSQL + Backend + Frontend)
```bash
cp .env.example .env
docker compose up --build -d
```

### 3. Run Benchmarks & Tests
```powershell
.\.venv\Scripts\python.exe -m experiments.run_benchmarks
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest tests/ -v
cd frontend && npm run build && npm test -- --run
```

---

## Documentation Index

- [Contributing Guidelines](CONTRIBUTING.md)
- [Repository Audit, Architecture Proposal & 100-Commit / 100-PR Roadmap](docs/planning/REPOSITORY_AUDIT_AND_ROADMAP.md)
- [System Architecture & API/DB Specifications](docs/architecture/SYSTEM_ARCHITECTURE.md)
- [Architecture Sequence & Data Flows](docs/diagrams/ARCHITECTURE_FLOWS.md)
- [REST & WebSocket API Reference](docs/api/API_REFERENCE.md)
- [Dataset Cards & Governance](docs/datasets/DATASET_CARDS.md)
- [Model Training & Reproducibility Guide](docs/guides/MODEL_TRAINING_GUIDE.md)
- [Installation, Model Training & Deployment Guide](docs/guides/INSTALLATION_TRAINING_DEPLOYMENT.md)
- [Literature Review, Existing vs. Proposed System & Methodology](docs/research/LITERATURE_REVIEW_AND_METHODOLOGY.md)
- [Quantitative Error & Confusion Matrix Analysis](docs/research/ERROR_ANALYSIS.md)
- [IEEE-Style Research Paper Draft](docs/research/RESEARCH_PAPER_DRAFT.md)
- [Final-Year B.Tech Project Report Structure](docs/report/FINAL_YEAR_PROJECT_REPORT.md)
- [Troubleshooting Guide](docs/guides/TROUBLESHOOTING.md)
- [Changelog](CHANGELOG.md)
- [Datasets Guide](datasets/README.md)
