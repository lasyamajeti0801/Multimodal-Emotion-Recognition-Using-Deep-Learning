# Quantitative Error & Confusion Matrix Analysis

Generated automatically from [`experiments/results/benchmark_summary.json`](../../experiments/results/benchmark_summary.json).

## Controlled Split — FacialSEResNet (PyTorch) (`facial_se_resnet_pytorch`)
- **Accuracy:** `0.9559` | **Macro F1:** `0.9522` | **ECE:** `0.0462`
- **Strongest Class:** `surprise` (F1 `1.0000`, support `13`)
- **Weakest Class:** `disgust` (F1 `0.8235`, support `10`)
- **Top Confusion Pairs:** `disgust -> neutral` (3)

## Controlled Split — TensorFlow CNN Baseline (`facial_cnn_tensorflow`)
- **Accuracy:** `0.1471` | **Macro F1:** `0.0366` | **ECE:** `0.3509`
- **Strongest Class:** `angry` (F1 `0.2564`, support `10`)
- **Weakest Class:** `disgust` (F1 `0.0000`, support `10`)
- **Top Confusion Pairs:** `surprise -> angry` (13), `sad -> angry` (12), `disgust -> angry` (10), `happy -> angry` (9), `neutral -> angry` (8)

## Controlled Split — SpeechCNNBiLSTM (PyTorch) (`speech_cnn_bilstm_pytorch`)
- **Accuracy:** `1.0000` | **Macro F1:** `1.0000` | **ECE:** `0.0177`
- **Strongest Class:** `surprise` (F1 `1.0000`, support `13`)
- **Weakest Class:** `angry` (F1 `1.0000`, support `10`)
- **Top Confusion Pairs:** None (0 misclassifications on this split).

## Controlled Split — TextBiGRUAttention (PyTorch) (`text_bigru_attention_pytorch`)
- **Accuracy:** `0.7794` | **Macro F1:** `0.8078` | **ECE:** `0.1503`
- **Strongest Class:** `fear` (F1 `1.0000`, support `6`)
- **Weakest Class:** `neutral` (F1 `0.5161`, support `8`)
- **Top Confusion Pairs:** `sad -> neutral` (5), `happy -> neutral` (4), `angry -> neutral` (3), `surprise -> neutral` (2), `disgust -> neutral` (1)

## Controlled Split — Gated Cross-Modal Attention Fusion (`fusion_gated_attention`)
- **Accuracy:** `1.0000` | **Macro F1:** `1.0000` | **ECE:** `0.0167`
- **Strongest Class:** `surprise` (F1 `1.0000`, support `13`)
- **Weakest Class:** `angry` (F1 `1.0000`, support `10`)
- **Top Confusion Pairs:** None (0 misclassifications on this split).

## Controlled Split — Feature-Level Concatenation Fusion (`fusion_feature_concat`)
- **Accuracy:** `1.0000` | **Macro F1:** `1.0000` | **ECE:** `0.2640`
- **Strongest Class:** `surprise` (F1 `1.0000`, support `13`)
- **Weakest Class:** `angry` (F1 `1.0000`, support `10`)
- **Top Confusion Pairs:** None (0 misclassifications on this split).

## Controlled Split — Decision-Level Entropy-Weighted Fusion (`fusion_decision_late`)
- **Accuracy:** `1.0000` | **Macro F1:** `1.0000` | **ECE:** `0.0820`
- **Strongest Class:** `surprise` (F1 `1.0000`, support `13`)
- **Weakest Class:** `angry` (F1 `1.0000`, support `10`)
- **Top Confusion Pairs:** None (0 misclassifications on this split).

## Public Benchmark — GoEmotions (Ekman 7-Class Subset, Apache-2.0) (`goemotions_text`)
- **Accuracy:** `0.4973` | **Macro F1:** `0.4049` | **ECE:** `0.0165`
- **Strongest Class:** `happy` (F1 `0.6687`, support `561`)
- **Weakest Class:** `fear` (F1 `0.2424`, support `30`)
- **Top Confusion Pairs:** `happy -> neutral` (83), `neutral -> angry` (77), `neutral -> surprise` (69), `neutral -> happy` (54), `happy -> angry` (50)

## Public Benchmark — MELD Utterances Text (ACL 2019, GPL-3.0) (`meld_text`)
- **Accuracy:** `0.4303` | **Macro F1:** `0.3228` | **ECE:** `0.0327`
- **Strongest Class:** `neutral` (F1 `0.5651`, support `1256`)
- **Weakest Class:** `fear` (F1 `0.0637`, support `50`)
- **Top Confusion Pairs:** `neutral -> sad` (203), `neutral -> surprise` (123), `neutral -> fear` (102), `neutral -> happy` (94), `neutral -> angry` (87)
