"""Speech Emotion Recognition pipeline: Librosa feature extraction, CNN-BiLSTM, and XAI."""

from ml.speech.features import AcousticFeatures, extract_acoustic_features, load_audio_bytes
from ml.speech.model import SpeechCNNBiLSTM
from ml.speech.predictor import SpeechEmotionPredictor

__all__ = [
    "AcousticFeatures",
    "SpeechCNNBiLSTM",
    "SpeechEmotionPredictor",
    "extract_acoustic_features",
    "load_audio_bytes",
]
