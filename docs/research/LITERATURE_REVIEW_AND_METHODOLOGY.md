# Literature Review, Existing vs. Proposed System & Methodology

## 1. Abstract
Single-modal emotion recognition systems suffer from environmental noise, facial occlusion, monotone speech, and textual ambiguity. This framework implements a modular, research-oriented Multimodal Emotion Recognition (MER) system integrating **Facial Expressions**, **Speech Acoustics**, and **Textual Semantics** into a **Gated Cross-Modal Attention Fusion** network trained with **Modality-Dropout** for missing-modality robustness, post-hoc **Temperature Scaling** calibration, and **multi-level Explainable AI (XAI)**.

## 2. Literature Review (Verified Foundational Works)
1. **Ekman, P. (1992).** *An argument for basic emotions.* Cognition & Emotion, 6(3–4), 169–200. Establishes universal discrete emotion categories adopted across facial and affective computing benchmarks.
2. **Goodfellow, I. J., et al. (2013).** *Challenges in representation learning: A report on three machine learning contests.* ICML Workshop / Neural Networks (FER-2013 benchmark).
3. **Livingstone, S. R., & Russo, F. A. (2018).** *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLOS ONE, 13(5), e0196391.
4. **Cao, H., et al. (2014).** *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset.* IEEE Transactions on Affective Computing, 5(4), 377–390.
5. **Poria, S., et al. (2019).** *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations.* ACL 2019.
6. **Demszky, D., et al. (2020).** *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL 2020.
7. **Hu, J., Shen, L., & Sun, G. (2018).** *Squeeze-and-Excitation Networks.* CVPR 2018 (channel attention adopted in `FacialSEResNet`).
8. **Selvaraju, R. R., et al. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
9. **Vaswani, A., et al. (2017).** *Attention Is All You Need.* NeurIPS 2017 (scaled dot-product multi-head attention adapted for cross-modal fusion).
10. **Guo, C., et al. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017 (post-hoc temperature scaling and ECE evaluation).

## 3. Existing System vs. Proposed System

| Dimension | Typical Existing Systems | Proposed MER Framework |
|---|---|---|
| **Modalities** | Single modality (face-only or text-only) | Unified 3-modality (Facial + Speech + Text) |
| **Missing Modalities** | Fails or degrades severely if a sensor drops | Masked Multi-Head Attention + Modality-Dropout training |
| **Fusion Strategy** | Simple concatenation or naive averaging | Compares Feature Concat, Decision Late, and Gated Cross-Modal Attention |
| **Explainability** | Black-box softmax labels | Grad-CAM + Acoustic Feature Saliency + Token Attention + Modality Weights |
| **Calibration** | Uncalibrated overconfident logits | Validation Temperature Scaling + ECE + Selective Risk-Coverage |
| **Evaluation Hygiene** | Random splits risking speaker leakage | Speaker/Dialogue-grouped leakage-free splitters |

## 4. Methodology & Mathematical Formulation

### 4.1 Modality Encoders
Each unimodal encoder maps raw input to a normalized $d = 128$ latent representation:
- **Facial ($e_v \in \mathbb{R}^{128}$):** OpenCV Haar ROI + CLAHE -> 4-stage `FacialSEResNet` with Squeeze-and-Excitation blocks.
- **Speech ($e_a \in \mathbb{R}^{128}$):** 16 kHz waveform -> 115-channel acoustic tensor (40 MFCCs, 64 Log-Mel bands, RMS, ZCR, spectral centroid/bandwidth/rolloff, YIN pitch $F_0$, 4-band spectral contrast) -> `SpeechCNNBiLSTM` with temporal attention pooling.
- **Text ($e_t \in \mathbb{R}^{128}$):** Contraction-expanded normalized tokens -> `TextBiGRUAttention` (and optional Hugging Face DistilRoBERTa wrapper).

### 4.2 Gated Cross-Modal Attention Fusion
Given availability mask $m \in \{0, 1\}^3$ and unimodal confidences $c \in [0, 1]^3$:
1. Modality embeddings are projected and augmented with learnable modality-type embeddings $\tau_i$:
   $$z_i = \text{LayerNorm}(W_i e_i + b_i) \odot m_i + \tau_i$$
2. Masked Multi-Head Self-Attention computes cross-modal contextual representations $Z' = \text{MHA}(Z, Z, Z; \text{key\_padding\_mask}=\neg m)$, preventing absent modalities from contributing keys/values.
3. A Reliability Gate computes normalized importance weights:
   $$\alpha_i = \frac{\exp(g([z'_i; c_i])) \cdot m_i}{\sum_{j=1}^3 \exp(g([z'_j; c_j])) \cdot m_j}$$
4. Fused representation $z_{\text{fused}} = \sum_{i=1}^3 \alpha_i z'_i$ feeds the temperature-calibrated 7-class classifier.

## 5. Limitations & Future Scope
- **Current Hardware Scope:** Models are trained and benchmarked on CPU; large-scale FER-2013/RAVDESS/MELD audio-video end-to-end training benefits from GPU acceleration.
- **Cross-Corpus Domain Shift:** Controlled paired multimodal splits validate fusion mechanics, while GoEmotions and MELD text splits measure real-world conversational/social generalization; future work includes full audio-visual MELD/RAVDESS alignment on GPU clusters.
- **Temporal Conversation Modeling:** Extending utterance-level fusion to multi-turn dialogue state tracking (e.g., DialogueRNN/Graph-based speaker memory).
