"""Integration test for the speech feature ablation runner."""

from __future__ import annotations

from pathlib import Path

from experiments.run_speech_ablation import run_speech_channel_ablation


def test_run_speech_channel_ablation(tmp_path: Path) -> None:
    out_json = tmp_path / "speech_ablation.json"
    res = run_speech_channel_ablation(output_path=out_json, samples_per_class=8, epochs=2)
    assert out_json.exists()
    reps = res["representations"]
    assert set(reps.keys()) == {"mfcc_only", "mfcc_plus_mel", "full_115ch_prosody_spectral"}
    assert reps["mfcc_only"]["channels"] == 40
    assert reps["mfcc_plus_mel"]["channels"] == 104
    assert reps["full_115ch_prosody_spectral"]["channels"] == 115
