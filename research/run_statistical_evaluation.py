"""Run paired bootstrap CIs and exact McNemar tests over trained checkpoint predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from experiments.controlled_benchmark import generate_controlled_multimodal_dataset
from ml.common.config import get_ml_config
from ml.facial.predictor import FacialEmotionPredictor
from ml.fusion.predictor import MultimodalFusionPredictor
from ml.speech.predictor import SpeechEmotionPredictor
from ml.text.predictor import TextEmotionPredictor
from research.statistical_tests import exact_mcnemar_test, paired_bootstrap_accuracy_ci


def run_statistical_significance_evaluation(output_path: Path | None = None) -> dict[str, Any]:
    """Evaluate trained checkpoints on the held-out test split with bootstrap CIs & McNemar tests."""
    cfg = get_ml_config()
    out_file = output_path or (cfg.project_root / "research" / "results" / "statistical_significance.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    data = generate_controlled_multimodal_dataset(samples_per_class=48, seed=cfg.seed)
    n = len(data.y)
    n_tr = int(0.65 * n)
    n_va = int(0.15 * n)
    sl = slice(n_tr + n_va, n)
    y_test = data.y[sl]

    fp = FacialEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "facial_se_cnn.pt")
    sp = SpeechEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "speech_cnn_bilstm.pt")
    tp = TextEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "text_paired_bigru.pt", try_hf_transformer=False)
    mm = MultimodalFusionPredictor(facial_predictor=fp, speech_predictor=sp, text_predictor=tp)

    with torch.no_grad():
        fl, fe = fp.model(torch.tensor(data.x_face[sl], dtype=torch.float32), return_embedding=True)
        f_probs = F.softmax(fl / fp.temperature, dim=1)
        f_pred = torch.argmax(f_probs, dim=1).numpy()

        sl_log, se, _ = sp.model(torch.tensor(data.x_speech[sl], dtype=torch.float32), return_details=True)
        s_probs = F.softmax(sl_log / sp.temperature, dim=1)
        s_pred = torch.argmax(s_probs, dim=1).numpy()

        t_ids = torch.tensor([tp.tokenizer.encode(t)[0] for t in data.texts[sl]], dtype=torch.long)
        tl_log, te, _ = tp.model(t_ids, return_details=True)
        t_probs = F.softmax(tl_log / tp.temperature, dim=1)
        t_pred = torch.argmax(t_probs, dim=1).numpy()

        mask = torch.ones((len(y_test), 3), dtype=torch.float32)
        confs = torch.stack(
            [f_probs.max(dim=1).values, s_probs.max(dim=1).values, t_probs.max(dim=1).values],
            dim=1,
        )
        mm_logits, _, _ = mm.attention_model(fe, se, te, mask, confs)
        mm_pred = torch.argmax(F.softmax(mm_logits / mm.temperature, dim=1), dim=1).numpy()

    bootstrap_cis = {
        "facial_se_resnet": paired_bootstrap_accuracy_ci(y_test, f_pred).to_dict(),
        "speech_cnn_bilstm": paired_bootstrap_accuracy_ci(y_test, s_pred).to_dict(),
        "text_bigru_attention": paired_bootstrap_accuracy_ci(y_test, t_pred).to_dict(),
        "fusion_gated_attention": paired_bootstrap_accuracy_ci(y_test, mm_pred).to_dict(),
    }

    mcnemar = {
        "fusion_vs_text": exact_mcnemar_test(y_test, mm_pred, t_pred),
        "fusion_vs_facial": exact_mcnemar_test(y_test, mm_pred, f_pred),
        "fusion_vs_speech": exact_mcnemar_test(y_test, mm_pred, s_pred),
    }

    report = {
        "test_samples": int(len(y_test)),
        "bootstrap_95_ci": bootstrap_cis,
        "mcnemar_tests": mcnemar,
    }
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_statistical_significance_evaluation(), indent=2))
