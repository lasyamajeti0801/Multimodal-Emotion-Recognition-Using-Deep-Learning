"""Integration tests verifying Shapley XAI fields inside MultimodalFusionPredictor."""

from __future__ import annotations

import numpy as np

from ml.fusion.predictor import MultimodalFusionPredictor


def test_multimodal_predictor_returns_shapley_values_and_shares() -> None:
    predictor = MultimodalFusionPredictor()
    img = np.full((64, 64, 3), 140, dtype=np.uint8)
    wav = 0.25 * np.sin(np.linspace(0, 80, 48000)).astype(np.float32)

    res = predictor.predict(
        image_bgr=img,
        audio_waveform=wav,
        text="I am genuinely delighted and excited!",
        include_xai=True,
    )
    assert set(res.shapley_values.keys()) == {"facial", "speech", "text"}
    assert set(res.shapley_shares.keys()) == {"facial", "speech", "text"}
    api_dict = predictor.to_api_dict(res)
    assert "shapley_values" in api_dict
    assert "shapley_shares" in api_dict

    res_no_speech = predictor.predict(image_bgr=img, text="Very happy today!", include_xai=True)
    assert res_no_speech.shapley_values["speech"] == 0.0
    assert res_no_speech.shapley_shares["speech"] == 0.0
