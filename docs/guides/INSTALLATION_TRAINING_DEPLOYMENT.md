# Installation, Model Training & Deployment Guide

## 1. Local Development Setup

### Prerequisites
- Python 3.11+ (tested on Python 3.13.3)
- Node.js 20+ and npm (tested on Node v24.18.0)
- Optional: Docker & Docker Compose for containerized PostgreSQL deployment

### Backend & ML Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt pytest pytest-asyncio ruff httpx
```

### Frontend Environment
```powershell
cd frontend
npm install
```

## 2. Dataset Acquisition & Training Benchmarks

### Downloading Open Text Benchmarks (GoEmotions & MELD)
```powershell
.\.venv\Scripts\python.exe -m datasets.download
```
For full audio-visual datasets:
- **FER-2013**: Place image folders or CSV under `datasets/raw/fer2013/`.
- **RAVDESS**: Place `Actor_01..Actor_24` WAV files under `datasets/raw/ravdess/`.
- **CREMA-D**: Place WAV files under `datasets/raw/cremad/`.

### Running Training & Evaluation Experiments
```powershell
.\.venv\Scripts\python.exe -m experiments.run_benchmarks
```
This trains all PyTorch/TensorFlow unimodal and multimodal models, runs temperature scaling calibration, evaluates missing-modality ablations across all 7 non-empty subsets, downloads and evaluates GoEmotions and MELD text splits, saves checkpoints to `ml/checkpoints/`, and writes verified metrics to `experiments/results/benchmark_summary.json`.

## 3. Database Migrations (Alembic)

Local development defaults to SQLite (`sqlite:///./mer_research.db`). To target PostgreSQL:
```powershell
$env:DATABASE_URL="postgresql+psycopg://mer_user:mer_password@localhost:5432/mer_db"
cd backend
..\.venv\Scripts\alembic.exe upgrade head
```

## 4. Running Locally

Terminal 1 (FastAPI Backend):
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2 (React + Vite Frontend):
```powershell
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173`. FastAPI Swagger UI is available at `http://127.0.0.1:8000/docs`.

## 5. Docker Compose Production Deployment

```bash
cp .env.example .env
docker compose up --build -d
```
- Frontend Dashboard: `http://localhost:8080`
- Backend API: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`

## 6. Running Automated Tests

```powershell
# Python linter + unit, ML, API, WebSocket, and DB tests
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Frontend TypeScript check, build, and Vitest component tests
cd frontend
npm run build
npm test -- --run
```

## 7. GitHub Actions CI Note
The CI pipeline definition is stored in `.github/workflows-template/ci.yml`. To activate it on GitHub Actions, authorize the `workflow` OAuth scope (`gh auth refresh -s workflow`) and copy it to `.github/workflows/ci.yml`.
