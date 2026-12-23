# Final-Year B.Tech CSE (AIML) Viva Defense & Research Walkthrough

## Key Architectural Talking Points
1. **Unimodal Backbones (Matched 128-d Representation Space)**
   - **Facial (`ml/facial/model.py`)**: `FacialSEResNet` with Squeeze-and-Excitation channel attention + spatial Grad-CAM overlays + geometric action-region proxies (`ml/facial/landmarks.py`).
   - **Speech (`ml/speech/model.py`)**: `SpeechCNNBiLSTM` with temporal self-attention pooling over 115 acoustic channels (40 MFCCs, 64 Log-Mel bands, pitch F0, RMS energy, ZCR, centroid, bandwidth, rolloff, spectral contrast).
   - **Text (`ml/text/model.py`, `ml/text/transformer_model.py`)**: `TextBiGRUAttention` with optional locally-cached Hugging Face Transformer wrapper (`HFTransformerEmotionWrapper`) and dual Attention vs Leave-One-Out Occlusion XAI.

2. **Multimodal Fusion & Missing-Modality Robustness (`ml/fusion/models.py`)**
   - `FeatureConcatFusionNet` (feature-level concatenation baseline with binary availability indicators).
   - `DecisionLevelFusion` (entropy-weighted late probabilistic fusion).
   - `GatedAttentionFusionNet` (cross-modal multi-head self-attention + reliability gating conditioned on unimodal prediction confidence).

3. **Explainability & Statistical Validation**
   - **Exact 3-Player Modality Shapley (`ml/fusion/shapley_xai.py`)**: Evaluates all 2^3 = 8 modality coalitions and satisfies exact efficiency (`sum(phi) == v(N) - v(empty)`).
   - **Statistical Significance (`research/statistical_tests.py`)**: Paired bootstrap confidence intervals and exact two-sided binomial McNemar tests against real experiment predictions.
