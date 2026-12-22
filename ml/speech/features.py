"""Acoustic feature extraction (MFCC, Mel-Spectrogram, pitch F0, ZCR, spectral features)."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass

import librosa
import numpy as np
import soundfile as sf


@dataclass
class AcousticFeatures:
    """Extracted speech tensor and interpretable prosodic/spectral summaries."""

    feature_matrix: np.ndarray  # shape (F, T), float32 standardized per utterance
    mel_preview: list[list[float]]  # downsampled 24x32 Mel spectrogram for UI heatmap
    waveform_preview: list[float]  # downsampled 64-point waveform envelope
    summary: dict[str, float]


def load_audio_bytes(audio_bytes: bytes, target_sr: int = 16000, duration_sec: float = 3.0) -> np.ndarray:
    """Decode WAV/FLAC/OGG/MP3 bytes into a mono float32 waveform of fixed target length."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")

    waveform: np.ndarray | None = None
    orig_sr: int = target_sr

    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        waveform = np.mean(data, axis=1)
        orig_sr = int(sr)
    except Exception:
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                orig_sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                if sampwidth == 2:
                    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                else:
                    pcm = np.frombuffer(frames, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
                if n_channels > 1:
                    pcm = pcm.reshape(-1, n_channels).mean(axis=1)
                waveform = pcm
        except Exception as exc:
            raise ValueError(f"Unsupported or corrupted audio payload: {exc}") from exc

    if waveform is None or len(waveform) == 0:
        raise ValueError("Decoded audio contains zero samples.")

    if orig_sr != target_sr:
        waveform = librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr)

    # Trim leading/trailing silence softly while guarding against all-silent clips
    if np.max(np.abs(waveform)) > 1e-4:
        trimmed, _ = librosa.effects.trim(waveform, top_db=30)
        if len(trimmed) >= int(0.25 * target_sr):
            waveform = trimmed

    target_len = int(round(target_sr * duration_sec))
    if len(waveform) < target_len:
        pad = target_len - len(waveform)
        waveform = np.pad(waveform, (0, pad), mode="constant")
    elif len(waveform) > target_len:
        waveform = waveform[:target_len]

    peak = float(np.max(np.abs(waveform)))
    if peak > 1e-6:
        waveform = waveform / peak
    return waveform.astype(np.float32)


def extract_acoustic_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
    n_mels: int = 64,
    hop_length: int = 512,
    n_fft: int = 1024,
) -> AcousticFeatures:
    """Compute MFCC, Mel-Spectrogram, pitch (F0), RMS, ZCR, and spectral statistics."""
    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim != 1:
        y = np.mean(y, axis=-1)

    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    log_mel = librosa.power_to_db(mel + 1e-9, ref=np.max)

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, n_bands=4)

    # Pitch estimation (YIN) with silent-signal guard
    if float(np.max(np.abs(y))) > 1e-4:
        try:
            f0 = librosa.yin(y, fmin=65.0, fmax=450.0, sr=sample_rate, frame_length=n_fft, hop_length=hop_length)
            f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            f0 = np.zeros(mfcc.shape[1], dtype=np.float32)
    else:
        f0 = np.zeros(mfcc.shape[1], dtype=np.float32)

    t_frames = mfcc.shape[1]
    f0_row = f0[:t_frames].reshape(1, -1)
    if f0_row.shape[1] < t_frames:
        f0_row = np.pad(f0_row, ((0, 0), (0, t_frames - f0_row.shape[1])))

    stacked = np.vstack(
        [
            mfcc,
            log_mel,
            rms,
            zcr,
            centroid / 4000.0,
            bandwidth / 4000.0,
            rolloff / 8000.0,
            f0_row / 450.0,
            contrast,  # 5 rows
        ]
    ).astype(np.float32)

    # Utterance-level channel standardization
    mean = np.mean(stacked, axis=1, keepdims=True)
    std = np.std(stacked, axis=1, keepdims=True) + 1e-5
    norm_matrix = (stacked - mean) / std

    # Mel spectrogram UI preview (24 freq bins x 32 time frames), normalized [0, 1]
    mel_min = float(np.min(log_mel))
    mel_max = float(np.max(log_mel))
    mel_norm = (log_mel - mel_min) / max(mel_max - mel_min, 1e-6)
    f_idx = np.linspace(0, mel_norm.shape[0] - 1, 24, dtype=int)
    t_idx = np.linspace(0, mel_norm.shape[1] - 1, 32, dtype=int)
    mel_preview = [[round(float(mel_norm[fi, ti]), 3) for ti in t_idx] for fi in f_idx]

    # Waveform amplitude envelope (64 points)
    chunks = np.array_split(np.abs(y), 64)
    waveform_preview = [round(float(np.max(c)) if len(c) else 0.0, 4) for c in chunks]

    voiced = f0[(f0 >= 70.0) & (f0 <= 440.0)]
    summary = {
        "duration_sec": round(float(len(y) / sample_rate), 3),
        "mean_pitch_hz": round(float(np.mean(voiced)) if len(voiced) else 0.0, 2),
        "pitch_std_hz": round(float(np.std(voiced)) if len(voiced) else 0.0, 2),
        "rms_energy_mean": round(float(np.mean(rms)), 5),
        "zcr_mean": round(float(np.mean(zcr)), 5),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 2),
        "mfcc_1_mean": round(float(np.mean(mfcc[0])), 3),
    }

    return AcousticFeatures(
        feature_matrix=norm_matrix,
        mel_preview=mel_preview,
        waveform_preview=waveform_preview,
        summary=summary,
    )
