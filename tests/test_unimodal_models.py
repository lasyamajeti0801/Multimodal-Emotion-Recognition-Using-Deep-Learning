"""Unit and inference pipeline tests for Facial, Speech, and Text emotion models."""

from __future__ import annotations

import io
import wave

import cv2
import numpy as np
import torch

from ml.common.taxonomy import EMOTION_LABELS
from ml.facial.detector import detect_and_preprocess_face
from ml.facial.gradcam import compute_gradcam_heatmap, render_gradcam_overlay_base64
from ml.facial.model import FacialSEResNet
from ml.facial.predictor import FacialEmotionPredictor
from ml.speech.features import extract_acoustic_features, load_audio_bytes
from ml.speech.model import SpeechCNNBiLSTM
from ml.speech.predictor import SpeechEmotionPredictor
from ml.text.model import TextBiGRUAttention
from ml.text.predictor import TextEmotionPredictor
from ml.text.preprocessor import SimpleWordTokenizer, clean_text


def _make_dummy_wav_bytes(freq_hz: float = 220.0, duration_sec: float = 1.5, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = (0.4 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())
    return buf.getvalue()


def test_facial_detector_model_and_gradcam() -> None:
    img = np.random.default_rng(1).integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
    det = detect_and_preprocess_face(img)
    assert det.tensor_input.shape == (1, 48, 48)
    assert det.gray_48x48.shape == (48, 48)

    model = FacialSEResNet()
    x = torch.from_numpy(det.tensor_input).unsqueeze(0)
    logits, emb = model(x, return_embedding=True)
    assert logits.shape == (1, 7)
    assert emb.shape == (1, 128)

    cam = compute_gradcam_heatmap(model, x, target_class=0)
    assert cam.shape == (48, 48)
    overlay = render_gradcam_overlay_base64(det.gray_48x48, cam)
    assert overlay.startswith("data:image/png;base64,")

    ok, png_buf = cv2.imencode(".png", img)
    assert ok
    predictor = FacialEmotionPredictor(checkpoint_path=None)
    pred = predictor.predict_image_bytes(png_buf.tobytes(), include_xai=True)
    assert pred.emotion in EMOTION_LABELS
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-3
    assert len(pred.embedding) == 128
    assert pred.facial_geometry is not None
    assert "facial_symmetry_score" in pred.facial_geometry


def test_speech_feature_extraction_and_predictor() -> None:
    wav_bytes = _make_dummy_wav_bytes(freq_hz=260.0)
    waveform = load_audio_bytes(wav_bytes, target_sr=16000, duration_sec=3.0)
    assert waveform.shape == (48000,)

    feats = extract_acoustic_features(waveform, sample_rate=16000)
    assert feats.feature_matrix.shape[0] == 115
    assert len(feats.mel_preview) == 24
    assert len(feats.waveform_preview) == 64
    assert "mean_pitch_hz" in feats.summary

    model = SpeechCNNBiLSTM(in_features=115)
    x = torch.from_numpy(feats.feature_matrix).unsqueeze(0)
    logits, emb, attn = model(x, return_details=True)
    assert logits.shape == (1, 7)
    assert emb.shape == (1, 128)
    assert abs(float(attn.sum().item()) - 1.0) < 1e-4

    predictor = SpeechEmotionPredictor(checkpoint_path=None)
    pred = predictor.predict_audio_bytes(wav_bytes, include_xai=True)
    assert pred.emotion in EMOTION_LABELS
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-3
    assert abs(sum(pred.feature_importance.values()) - 1.0) < 1e-2


def test_text_preprocessing_model_and_predictor() -> None:
    cleaned = clean_text("I'm SO happy!! Check https://example.com @user")
    assert "i am" in cleaned
    assert "https" not in cleaned

    tok = SimpleWordTokenizer.fit(["i am happy today", "this makes me angry"])
    ids, tokens = tok.encode("I'm happy")
    assert len(ids) == tok.max_length
    assert tokens == ["i", "am", "happy"]

    model = TextBiGRUAttention(vocab_size=100)
    t_ids = torch.tensor([ids], dtype=torch.long)
    logits, emb, attn = model(t_ids, return_details=True)
    assert logits.shape == (1, 7)
    assert emb.shape == (1, 128)
    assert abs(float(attn.sum().item()) - 1.0) < 1e-4

    predictor = TextEmotionPredictor(checkpoint_path=None, try_hf_transformer=False)
    pred = predictor.predict("I am genuinely excited and happy!", include_xai=True)
    assert pred.emotion in EMOTION_LABELS
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-3
    assert len(pred.token_attributions) > 0
