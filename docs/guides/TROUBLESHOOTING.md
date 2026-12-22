# Troubleshooting Guide

## 1. Windows Python 3.13 + NumPy / OpenCV Warning
- **Symptom:** `opencv-python` reports a peer warning when `numpy>=2.3` is installed in `.venv`.
- **Resolution:** All image/array shapes in `ml/facial/` and `tests/` are tested cleanly under `.venv`; if compiling C extensions on Windows, prefer `python -m venv .venv --system-site-packages` with the CPU PyTorch index (`https://download.pytorch.org/whl/cpu`).

## 2. Webcam or Microphone Permission Denied in Browser
- **Symptom:** `RealtimePage` or `SpeechPage` displays `Permission denied`.
- **Resolution:** Ensure the dashboard is served over `http://localhost:5173` / `http://127.0.0.1:5173` (secure browser context) and camera/microphone permissions are granted. Note that `WavMicRecorder` outputs 16 kHz mono 16-bit RIFF WAV directly without requiring `ffmpeg`.

## 3. PostgreSQL vs. Local SQLite Database
- **Symptom:** Connection refused on port `5432`.
- **Resolution:** Local development defaults to SQLite (`sqlite:///./mer_research.db`). Set `DATABASE_URL=postgresql+psycopg://...` only when PostgreSQL is running (e.g., via `docker compose up`).

## 4. GitHub Actions Workflow Push Scope
- **Symptom:** GitHub rejects pushes modifying `.github/workflows/*.yml` with `refusing to allow an OAuth App to create or update workflow`.
- **Resolution:** Refresh the GitHub CLI token with workflow scope (`gh auth refresh -s workflow`) and copy `.github/workflows-template/ci.yml` to `.github/workflows/ci.yml`.
