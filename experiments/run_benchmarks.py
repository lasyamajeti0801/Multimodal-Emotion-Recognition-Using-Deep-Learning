"""End-to-end training & evaluation benchmark runner exporting real metrics JSON."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from datasets.download import download_goemotions, download_meld_text
from datasets.loaders import load_goemotions_tsv_samples, load_meld_csv_samples
from experiments.controlled_benchmark import generate_controlled_multimodal_dataset
from ml.common.config import get_ml_config
from ml.common.metrics import compute_classification_metrics
from ml.common.seed import set_global_seed
from ml.facial.tf_baseline import build_tf_facial_cnn
from ml.training.train_fusion import train_and_evaluate_fusion
from ml.training.train_unimodal import train_facial_model, train_speech_model, train_text_model


def _run_public_text_benchmarks(cfg) -> dict[str, Any]:
    """Download and evaluate TextBiGRUAttention on real GoEmotions and MELD splits."""
    results: dict[str, Any] = {}

    # 1. GoEmotions (Apache-2.0)
    try:
        go_dir = download_goemotions(cfg.datasets_raw_dir)
        label_names = [
            line.strip()
            for line in (go_dir / "emotions.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tr = load_goemotions_tsv_samples(go_dir / "train.tsv", label_names, "train")[:6000]
        va = load_goemotions_tsv_samples(go_dir / "dev.tsv", label_names, "dev")[:1500]
        te = load_goemotions_tsv_samples(go_dir / "test.tsv", label_names, "test")[:1500]

        res, _, _ = train_text_model(
            train_texts=[s.text or "" for s in tr],
            y_train=np.array([s.label_idx for s in tr], dtype=np.int64),
            val_texts=[s.text or "" for s in va],
            y_val=np.array([s.label_idx for s in va], dtype=np.int64),
            test_texts=[s.text or "" for s in te],
            y_test=np.array([s.label_idx for s in te], dtype=np.int64),
            checkpoint_path=cfg.checkpoints_dir / "text_goemotions_bigru.pt",
            dataset_name="GoEmotions (Ekman 7-Class Subset, Apache-2.0)",
            epochs=8,
            seed=cfg.seed,
        )
        results["goemotions_text"] = {
            "model_name": res.model_name,
            "dataset_name": res.dataset_name,
            "train_samples": len(tr),
            "val_samples": len(va),
            "test_samples": len(te),
            "train_seconds": res.train_seconds,
            "temperature": res.temperature,
            "metrics": res.test_metrics,
            "training_history": res.history,
        }
    except Exception as exc:
        results["goemotions_text_error"] = str(exc)

    # 2. MELD Utterances CSV (GPL-3.0)
    try:
        meld_dir = download_meld_text(cfg.datasets_raw_dir)
        m_tr = load_meld_csv_samples(meld_dir / "train_sent_emo.csv", "train")
        m_va = load_meld_csv_samples(meld_dir / "dev_sent_emo.csv", "dev")
        m_te = load_meld_csv_samples(meld_dir / "test_sent_emo.csv", "test")

        res_m, _, _ = train_text_model(
            train_texts=[s.text or "" for s in m_tr],
            y_train=np.array([s.label_idx for s in m_tr], dtype=np.int64),
            val_texts=[s.text or "" for s in m_va],
            y_val=np.array([s.label_idx for s in m_va], dtype=np.int64),
            test_texts=[s.text or "" for s in m_te],
            y_test=np.array([s.label_idx for s in m_te], dtype=np.int64),
            checkpoint_path=cfg.checkpoints_dir / "text_bigru_attn.pt",
            dataset_name="MELD Utterances Text (ACL 2019, GPL-3.0)",
            epochs=10,
            seed=cfg.seed,
        )
        results["meld_text"] = {
            "model_name": res_m.model_name,
            "dataset_name": res_m.dataset_name,
            "train_samples": len(m_tr),
            "val_samples": len(m_va),
            "test_samples": len(m_te),
            "train_seconds": res_m.train_seconds,
            "temperature": res_m.temperature,
            "metrics": res_m.test_metrics,
            "training_history": res_m.history,
        }
    except Exception as exc:
        results["meld_text_error"] = str(exc)

    return results


def run_all_benchmarks(output_path: Path | None = None, reuse_public: bool = False) -> dict[str, Any]:
    """Train unimodal + TF baseline + multimodal fusion models and export real metrics."""
    cfg = get_ml_config()
    set_global_seed(cfg.seed)
    out_file = output_path or (cfg.experiments_results_dir / "benchmark_summary.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Generate controlled multimodal dataset (V + A + T) with realistic sensor/lexical ambiguity
    data = generate_controlled_multimodal_dataset(samples_per_class=48, seed=cfg.seed)  # 336 samples
    n = len(data.y)
    n_tr = int(0.65 * n)
    n_va = int(0.15 * n)

    idx_tr = slice(0, n_tr)
    idx_va = slice(n_tr, n_tr + n_va)
    idx_te = slice(n_tr + n_va, n)

    ds_label = "Controlled Multimodal Signal Benchmark (V+A+T Paired Split)"

    # 1. Facial PyTorch SE-ResNet
    face_res, face_emb_te, face_prob_te = train_facial_model(
        data.x_face[idx_tr], data.y[idx_tr],
        data.x_face[idx_va], data.y[idx_va],
        data.x_face[idx_te], data.y[idx_te],
        checkpoint_path=cfg.checkpoints_dir / "facial_se_cnn.pt",
        dataset_name=ds_label,
        epochs=14,
        seed=cfg.seed,
    )

    # 2. Facial TensorFlow CNN baseline (comparison)
    tf_model = build_tf_facial_cnn(input_shape=(48, 48, 1))
    xf_tr = np.transpose(data.x_face[idx_tr], (0, 2, 3, 1))
    xf_va = np.transpose(data.x_face[idx_va], (0, 2, 3, 1))
    xf_te = np.transpose(data.x_face[idx_te], (0, 2, 3, 1))
    tf_model.fit(xf_tr, data.y[idx_tr], validation_data=(xf_va, data.y[idx_va]), epochs=22, batch_size=24, verbose=0)
    tf_probs = tf_model.predict(xf_te, verbose=0)
    tf_metrics = compute_classification_metrics(data.y[idx_te], tf_probs).to_dict()

    # 3. Speech PyTorch CNN-BiLSTM
    speech_res, speech_emb_te, speech_prob_te = train_speech_model(
        data.x_speech[idx_tr], data.y[idx_tr],
        data.x_speech[idx_va], data.y[idx_va],
        data.x_speech[idx_te], data.y[idx_te],
        checkpoint_path=cfg.checkpoints_dir / "speech_cnn_bilstm.pt",
        dataset_name=ds_label,
        epochs=16,
        seed=cfg.seed,
    )

    # 4. Text PyTorch BiGRU-Attention (controlled paired checkpoint for fusion alignment)
    text_res, text_emb_te, text_prob_te = train_text_model(
        data.texts[idx_tr], data.y[idx_tr],
        data.texts[idx_va], data.y[idx_va],
        data.texts[idx_te], data.y[idx_te],
        checkpoint_path=cfg.checkpoints_dir / "text_paired_bigru.pt",
        dataset_name=ds_label,
        epochs=16,
        seed=cfg.seed,
    )

    # Extract train/val embeddings from the trained unimodal encoders for fusion training
    import torch
    import torch.nn.functional as F

    from ml.facial.predictor import FacialEmotionPredictor
    from ml.speech.predictor import SpeechEmotionPredictor
    from ml.text.predictor import TextEmotionPredictor

    fp = FacialEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "facial_se_cnn.pt")
    sp = SpeechEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "speech_cnn_bilstm.pt")
    tp = TextEmotionPredictor(checkpoint_path=cfg.checkpoints_dir / "text_paired_bigru.pt", try_hf_transformer=False)

    def _encode_split(sl: slice):
        with torch.no_grad():
            f_t = torch.tensor(data.x_face[sl], dtype=torch.float32)
            fl, fe = fp.model(f_t, return_embedding=True)
            fc = torch.max(F.softmax(fl / fp.temperature, dim=1), dim=1).values

            s_t = torch.tensor(data.x_speech[sl], dtype=torch.float32)
            sl_log, se, _ = sp.model(s_t, return_details=True)
            sc = torch.max(F.softmax(sl_log / sp.temperature, dim=1), dim=1).values

            t_ids = torch.tensor([tp.tokenizer.encode(txt)[0] for txt in data.texts[sl]], dtype=torch.long)
            tl_log, te, _ = tp.model(t_ids, return_details=True)
            tc = torch.max(F.softmax(tl_log / tp.temperature, dim=1), dim=1).values

        confs = torch.stack([fc, sc, tc], dim=1).numpy()
        return (fe.numpy(), se.numpy(), te.numpy()), confs

    emb_tr, conf_tr = _encode_split(idx_tr)
    emb_va, conf_va = _encode_split(idx_va)
    _, conf_te = _encode_split(idx_te)

    fusion_out = train_and_evaluate_fusion(
        emb_train=emb_tr,
        conf_train=conf_tr,
        y_train=data.y[idx_tr],
        emb_val=emb_va,
        conf_val=conf_va,
        y_val=data.y[idx_va],
        emb_test=(face_emb_te, speech_emb_te, text_emb_te),
        conf_test=conf_te,
        y_test=data.y[idx_te],
        probs_test_unimodal=(face_prob_te, speech_prob_te, text_prob_te),
        attention_ckpt=cfg.checkpoints_dir / "fusion_gated_attention.pt",
        feature_ckpt=cfg.checkpoints_dir / "fusion_feature_concat.pt",
        epochs=24,
        seed=cfg.seed,
    )

    if reuse_public and out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        public_text_results = existing.get("public_dataset_benchmarks") or _run_public_text_benchmarks(cfg)
    else:
        public_text_results = _run_public_text_benchmarks(cfg)

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": cfg.seed,
        "controlled_multimodal_split": {
            "dataset_name": ds_label,
            "total_samples": n,
            "train_samples": n_tr,
            "val_samples": n_va,
            "test_samples": n - n_tr - n_va,
            "models": {
                "facial_se_resnet_pytorch": {
                    "model_name": face_res.model_name,
                    "train_seconds": face_res.train_seconds,
                    "temperature": face_res.temperature,
                    "metrics": face_res.test_metrics,
                    "training_history": face_res.history,
                },
                "facial_cnn_tensorflow": {
                    "model_name": "TensorFlow CNN Baseline",
                    "metrics": tf_metrics,
                },
                "speech_cnn_bilstm_pytorch": {
                    "model_name": speech_res.model_name,
                    "train_seconds": speech_res.train_seconds,
                    "temperature": speech_res.temperature,
                    "metrics": speech_res.test_metrics,
                    "training_history": speech_res.history,
                },
                "text_bigru_attention_pytorch": {
                    "model_name": text_res.model_name,
                    "train_seconds": text_res.train_seconds,
                    "temperature": text_res.temperature,
                    "metrics": text_res.test_metrics,
                    "training_history": text_res.history,
                },
                "fusion_gated_attention": {
                    "model_name": "Gated Cross-Modal Attention Fusion",
                    "train_seconds": fusion_out.train_seconds,
                    "metrics": fusion_out.attention_metrics,
                },
                "fusion_feature_concat": {
                    "model_name": "Feature-Level Concatenation Fusion",
                    "metrics": fusion_out.feature_metrics,
                },
                "fusion_decision_late": {
                    "model_name": "Decision-Level Entropy-Weighted Fusion",
                    "metrics": fusion_out.decision_metrics,
                },
            },
            "missing_modality_ablation": fusion_out.missing_modality_ablation,
            "confidence_rejection_curve": fusion_out.confidence_rejection_curve,
        },
        "public_dataset_benchmarks": public_text_results,
    }

    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys

    reuse = "--reuse-public" in sys.argv
    report = run_all_benchmarks(reuse_public=reuse)
    print(json.dumps({
        "controlled_models": {
            k: v["metrics"]["accuracy"]
            for k, v in report["controlled_multimodal_split"]["models"].items()
        },
        "public_datasets": {
            k: v["metrics"]["accuracy"] if isinstance(v, dict) and "metrics" in v else v
            for k, v in report["public_dataset_benchmarks"].items()
        },
    }, indent=2))
