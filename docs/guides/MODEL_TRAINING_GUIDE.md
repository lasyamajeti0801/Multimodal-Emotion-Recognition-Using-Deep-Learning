# Model Training & Reproducibility Guide

## 1. Deterministic Environment Setup
All training scripts fix random seeds via `ml.common.seed.set_global_seed(seed=42)` across Python `random`, NumPy, and PyTorch.

## 2. Acquiring Public Datasets
- **Text Benchmarks (Automatic):**
  ```powershell
  .\.venv\Scripts\python.exe -m datasets.download
  ```
  Downloads GoEmotions (`train.tsv`, `dev.tsv`, `test.tsv`, `emotions.txt`) and MELD CSVs (`train_sent_emo.csv`, `dev_sent_emo.csv`, `test_sent_emo.csv`).
- **Facial & Audio-Visual Benchmarks (Manual Placement due to Kaggle/Zenodo/GitHub size):**
  - `datasets/raw/fer2013/` (`train/<emotion>/*.png`, `test/<emotion>/*.png`)
  - `datasets/raw/ravdess/` (`Actor_01/*.wav` .. `Actor_24/*.wav`)
  - `datasets/raw/cremad/` (`*.wav`)

## 3. Running End-to-End Benchmarks
```powershell
.\.venv\Scripts\python.exe -m experiments.run_benchmarks
```
This script:
1. Trains `FacialSEResNet` (PyTorch) and `tf_facial_cnn_baseline` (TensorFlow/Keras).
2. Trains `SpeechCNNBiLSTM` over 115-channel Librosa representations.
3. Trains `TextBiGRUAttention` on paired data, GoEmotions (6,000/1,500/1,500), and MELD (9,989/1,109/2,610).
4. Trains `GatedAttentionFusionNet` and `FeatureConcatFusionNet` with stochastic Modality-Dropout.
5. Fits post-hoc Temperature Scaling on validation logits (`ml/training/calibration.py`).
6. Evaluates all 7 non-empty modality subsets (`V`, `A`, `T`, `V+A`, `V+T`, `A+T`, `V+A+T`) and selective confidence-rejection thresholds.
7. Saves model weights to `ml/checkpoints/*.pt` and metrics to `experiments/results/benchmark_summary.json`.

## 4. Using a Hugging Face Transformer for Text
By default, `MER_ENABLE_HF_DOWNLOAD=false` ensures offline/CPU deterministic execution. To enable `j-hartmann/emotion-english-distilroberta-base` download:
```powershell
$env:MER_ENABLE_HF_DOWNLOAD="true"
```
