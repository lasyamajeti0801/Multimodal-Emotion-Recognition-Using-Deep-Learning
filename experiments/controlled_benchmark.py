"""Signal-grounded controlled multimodal benchmark suite (used when large A/V raw archives are absent)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ml.common.taxonomy import EMOTION_LABELS, LABEL_TO_IDX
from ml.speech.features import extract_acoustic_features

# Emotion-specific acoustic profiles (F0 Hz, vibrato/jitter Hz, speech envelope rate, harmonic brightness)
_SPEECH_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "angry": (245.0, 14.0, 7.5, 0.85),
    "disgust": (155.0, 6.0, 3.2, 0.45),
    "fear": (285.0, 18.0, 8.8, 0.65),
    "happy": (235.0, 9.0, 6.2, 0.80),
    "neutral": (140.0, 2.5, 3.5, 0.35),
    "sad": (118.0, 3.0, 2.0, 0.20),
    "surprise": (315.0, 11.0, 7.0, 0.75),
}

_TEXT_TEMPLATES: dict[str, list[str]] = {
    "angry": [
        "this is completely unacceptable and infuriating right now",
        "i am furious about how badly this failed",
        "stop wasting my time with these broken excuses",
        "nothing works and i am getting really angry",
    ],
    "disgust": [
        "that was utterly revolting and disgusting to witness",
        "i feel sickened by how foul and gross that looked",
        "what a repulsive and distasteful mess",
        "it turns my stomach just thinking about that",
    ],
    "fear": [
        "i am terrified and anxious about what happens next",
        "my heart is racing because this feels dangerous and scary",
        "i feel nervous and afraid of losing control",
        "something ominous is happening and i am panicked",
    ],
    "happy": [
        "i am genuinely thrilled and delighted with this wonderful news",
        "everything feels joyful bright and exciting today",
        "thank you so much this made me smile all day",
        "what a fantastic achievement i feel proud and grateful",
    ],
    "neutral": [
        "the meeting is scheduled for three in the afternoon",
        "please review the attached document and confirm receipt",
        "today the weather report lists mild temperatures",
        "we recorded the standard baseline measurements",
    ],
    "sad": [
        "i feel deeply heartbroken lonely and disappointed today",
        "nothing seems to go right and i feel hopeless",
        "it hurts so much to say goodbye after everything",
        "i am grieving and feeling very low right now",
    ],
    "surprise": [
        "wait what i cannot believe that actually happened!",
        "oh wow that sudden announcement completely shocked me!",
        "i never expected such an astonishing turn of events!",
        "whoa that caught everyone totally off guard!",
    ],
}


@dataclass
class ControlledMultimodalSplit:
    x_face: np.ndarray  # (N, 1, 48, 48)
    x_speech: np.ndarray  # (N, 115, T)
    texts: list[str]
    y: np.ndarray  # (N,)


def _render_expression_face(emotion: str, rng: np.random.Generator) -> np.ndarray:
    """Render a 48x48 normalized grayscale facial geometry patch encoding expression cues."""
    canvas = np.full((48, 48), 115.0, dtype=np.float32)
    # Face oval
    cv2.ellipse(canvas, (24, 24), (17, 20), 0, 0, 360, 178.0, -1)
    # Subtle illumination + sensor noise
    grad = np.linspace(-10, 10, 48, dtype=np.float32)[None, :]
    canvas += grad * float(rng.uniform(-1.0, 1.0))

    eye_open = 3
    brow_y_inner = 14
    brow_y_outer = 14
    mouth_curve = 0
    mouth_open = 1

    if emotion == "happy":
        mouth_curve = 5
        mouth_open = 3
        brow_y_inner, brow_y_outer = 13, 13
    elif emotion == "sad":
        mouth_curve = -4
        brow_y_inner, brow_y_outer = 12, 16
        eye_open = 2
    elif emotion == "angry":
        mouth_curve = -3
        brow_y_inner, brow_y_outer = 16, 12
        eye_open = 2
    elif emotion == "fear":
        eye_open = 4
        brow_y_inner, brow_y_outer = 11, 13
        mouth_open = 4
    elif emotion == "surprise":
        eye_open = 5
        brow_y_inner, brow_y_outer = 10, 10
        mouth_open = 6
    elif emotion == "disgust":
        brow_y_inner, brow_y_outer = 15, 13
        mouth_curve = -2
        cv2.line(canvas, (21, 23), (27, 23), 90.0, 2)  # nose scrunch

    jx = int(rng.integers(-1, 2))
    jy = int(rng.integers(-1, 2))
    # Eyes
    cv2.ellipse(canvas, (17 + jx, 19 + jy), (3, eye_open), 0, 0, 360, 45.0, -1)
    cv2.ellipse(canvas, (31 + jx, 19 + jy), (3, eye_open), 0, 0, 360, 45.0, -1)
    # Eyebrows
    cv2.line(canvas, (13 + jx, brow_y_outer + jy), (20 + jx, brow_y_inner + jy), 40.0, 2)
    cv2.line(canvas, (28 + jx, brow_y_inner + jy), (35 + jx, brow_y_outer + jy), 40.0, 2)
    # Mouth
    pts = np.array(
        [
            [17 + jx, 33 + jy],
            [24 + jx, 33 + mouth_curve + jy],
            [31 + jx, 33 + jy],
        ],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [pts], isClosed=False, color=42.0, thickness=max(1, mouth_open))
    if mouth_open >= 4:
        cv2.ellipse(canvas, (24 + jx, 34 + jy), (4, mouth_open // 2 + 1), 0, 0, 360, 32.0, -1)

    noise = rng.normal(0.0, 14.0, size=canvas.shape).astype(np.float32)
    out = np.clip(canvas + noise, 0.0, 255.0)
    # Simulate partial facial occlusion / motion blur on ~28% of samples
    if rng.random() < 0.28:
        if rng.random() < 0.5:
            # Lower-face occlusion (mask/hand)
            out[28:44, 10:38] = float(rng.uniform(95.0, 145.0))
        else:
            out = cv2.GaussianBlur(out, (7, 7), 2.2)
    out = out / 255.0
    return out[None, :, :].astype(np.float32)


def _synthesize_speech_waveform(emotion: str, rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Synthesize a 3.0s harmonic prosodic signal matching emotion F0, jitter, and envelope."""
    f0, vibrato, env_rate, brightness = _SPEECH_PROFILES[emotion]
    f0 = f0 * float(rng.uniform(0.92, 1.08))
    t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
    phase_mod = np.sin(2.0 * np.pi * vibrato * t) * 0.04
    inst_f0 = f0 * (1.0 + phase_mod)
    carrier = (
        0.55 * np.sin(2.0 * np.pi * inst_f0 * t)
        + 0.30 * brightness * np.sin(4.0 * np.pi * inst_f0 * t)
        + 0.15 * brightness * np.sin(6.0 * np.pi * inst_f0 * t)
    )
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * env_rate * t + float(rng.uniform(0, 3.14))))
    snr_noise = 0.22 if rng.random() < 0.28 else 0.05
    wave = carrier * envelope + rng.normal(0.0, snr_noise, size=t.shape).astype(np.float32)
    peak = float(np.max(np.abs(wave)))
    return (wave / max(peak, 1e-6)).astype(np.float32)


def generate_controlled_multimodal_dataset(
    samples_per_class: int = 36,
    seed: int = 42,
) -> ControlledMultimodalSplit:
    """Generate paired (Facial, Speech, Text) samples for controlled architecture & fusion benchmarking."""
    rng = np.random.default_rng(seed)
    faces: list[np.ndarray] = []
    speeches: list[np.ndarray] = []
    texts: list[str] = []
    labels: list[int] = []

    for emotion in EMOTION_LABELS:
        lbl = LABEL_TO_IDX[emotion]
        templates = _TEXT_TEMPLATES[emotion]
        for i in range(samples_per_class):
            faces.append(_render_expression_face(emotion, rng))
            wav = _synthesize_speech_waveform(emotion, rng)
            feats = extract_acoustic_features(wav, sample_rate=16000)
            speeches.append(feats.feature_matrix)
            base_txt = templates[i % len(templates)]
            # Simulate realistic conversational lexical ambiguity (~25% neutral/understated phrasing)
            if rng.random() < 0.25:
                base_txt = _TEXT_TEMPLATES["neutral"][i % len(_TEXT_TEMPLATES["neutral"])]
            else:
                words = base_txt.split()
                if len(words) > 4 and rng.random() < 0.35:
                    drop_i = int(rng.integers(0, len(words)))
                    base_txt = " ".join(w for j, w in enumerate(words) if j != drop_i)
            texts.append(base_txt)
            labels.append(lbl)

    perm = rng.permutation(len(labels))
    x_face = np.stack(faces)[perm]
    x_speech = np.stack(speeches)[perm]
    texts_perm = [texts[int(i)] for i in perm]
    y_arr = np.asarray(labels, dtype=np.int64)[perm]
    return ControlledMultimodalSplit(x_face=x_face, x_speech=x_speech, texts=texts_perm, y=y_arr)
