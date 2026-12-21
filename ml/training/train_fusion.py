"""Training & missing-modality evaluation for Multimodal Fusion architectures."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ml.common.metrics import compute_classification_metrics
from ml.common.seed import set_global_seed
from ml.fusion.models import DecisionLevelFusion, FeatureConcatFusionNet, GatedAttentionFusionNet
from ml.training.calibration import fit_temperature_scaling


@dataclass
class FusionBenchmarkOutput:
    attention_metrics: dict[str, Any]
    feature_metrics: dict[str, Any]
    decision_metrics: dict[str, Any]
    missing_modality_ablation: dict[str, dict[str, Any]]
    confidence_rejection_curve: list[dict[str, float]]
    train_seconds: float


def _sample_modality_dropout_masks(batch_size: int, rng: np.random.Generator) -> np.ndarray:
    """Sample binary masks over {facial, speech, text}, keeping >= 1 modality active."""
    choices = np.array(
        [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    idx = rng.integers(0, len(choices), size=batch_size)
    return choices[idx]


def train_and_evaluate_fusion(
    emb_train: tuple[np.ndarray, np.ndarray, np.ndarray],
    conf_train: np.ndarray,
    y_train: np.ndarray,
    emb_val: tuple[np.ndarray, np.ndarray, np.ndarray],
    conf_val: np.ndarray,
    y_val: np.ndarray,
    emb_test: tuple[np.ndarray, np.ndarray, np.ndarray],
    conf_test: np.ndarray,
    y_test: np.ndarray,
    probs_test_unimodal: tuple[np.ndarray, np.ndarray, np.ndarray],
    attention_ckpt: Path,
    feature_ckpt: Path,
    epochs: int = 20,
    seed: int = 42,
) -> FusionBenchmarkOutput:
    """Train GatedAttentionFusionNet and FeatureConcatFusionNet with Modality Dropout, then benchmark."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    ev_tr, ea_tr, et_tr = (torch.tensor(a, dtype=torch.float32) for a in emb_train)
    ev_va, ea_va, et_va = (torch.tensor(a, dtype=torch.float32) for a in emb_val)
    ev_te, ea_te, et_te = (torch.tensor(a, dtype=torch.float32) for a in emb_test)

    c_tr = torch.tensor(conf_train, dtype=torch.float32)
    c_va = torch.tensor(conf_val, dtype=torch.float32)
    c_te = torch.tensor(conf_test, dtype=torch.float32)

    y_tr_t = torch.tensor(y_train, dtype=torch.long)
    full_mask_val = torch.ones((len(y_val), 3), dtype=torch.float32)
    full_mask_te = torch.ones((len(y_test), 3), dtype=torch.float32)

    attn_net = GatedAttentionFusionNet(embedding_dim=ev_tr.shape[1])
    feat_net = FeatureConcatFusionNet(embedding_dim=ev_tr.shape[1])

    opt_a = torch.optim.AdamW(attn_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    opt_f = torch.optim.AdamW(feat_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(TensorDataset(ev_tr, ea_tr, et_tr, c_tr, y_tr_t), batch_size=32, shuffle=True)

    best_f1_a = -1.0
    best_state_a = None
    best_f1_f = -1.0
    best_state_f = None

    for _epoch in range(epochs):
        attn_net.train()
        feat_net.train()
        for bv, ba, bt, bc, by in loader:
            mask = torch.tensor(_sample_modality_dropout_masks(len(by), rng), dtype=torch.float32)

            opt_a.zero_grad(set_to_none=True)
            logits_a, _, _ = attn_net(bv, ba, bt, mask, bc)
            loss_a = criterion(logits_a, by)
            loss_a.backward()
            opt_a.step()

            opt_f.zero_grad(set_to_none=True)
            logits_f = feat_net(bv, ba, bt, mask)
            loss_f = criterion(logits_f, by)
            loss_f.backward()
            opt_f.step()

        attn_net.eval()
        feat_net.eval()
        with torch.no_grad():
            va_logits_a, _, _ = attn_net(ev_va, ea_va, et_va, full_mask_val, c_va)
            va_probs_a = F.softmax(va_logits_a, dim=1).numpy()
            f1_a = compute_classification_metrics(y_val, va_probs_a).macro_f1
            if f1_a > best_f1_a:
                best_f1_a = f1_a
                best_state_a = {k: v.cpu().clone() for k, v in attn_net.state_dict().items()}

            va_logits_f = feat_net(ev_va, ea_va, et_va, full_mask_val)
            va_probs_f = F.softmax(va_logits_f, dim=1).numpy()
            f1_f = compute_classification_metrics(y_val, va_probs_f).macro_f1
            if f1_f > best_f1_f:
                best_f1_f = f1_f
                best_state_f = {k: v.cpu().clone() for k, v in feat_net.state_dict().items()}

    if best_state_a is not None:
        attn_net.load_state_dict(best_state_a)
    if best_state_f is not None:
        feat_net.load_state_dict(best_state_f)

    attn_net.eval()
    feat_net.eval()
    with torch.no_grad():
        va_logits_a, _, _ = attn_net(ev_va, ea_va, et_va, full_mask_val, c_va)
        temp_a = fit_temperature_scaling(va_logits_a.numpy(), y_val)

        te_logits_a, _, _ = attn_net(ev_te, ea_te, et_te, full_mask_te, c_te)
        te_probs_a = F.softmax(te_logits_a / temp_a, dim=1).numpy()

        te_logits_f = feat_net(ev_te, ea_te, et_te, full_mask_te)
        te_probs_f = F.softmax(te_logits_f, dim=1).numpy()

    attention_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": attn_net.state_dict(), "temperature": temp_a}, attention_ckpt)
    torch.save({"model_state_dict": feat_net.state_dict()}, feature_ckpt)

    # Decision-level fusion evaluation
    dec_fuser = DecisionLevelFusion()
    pv, pa, pt = probs_test_unimodal
    dec_probs = np.vstack([dec_fuser.fuse([pv[i], pa[i], pt[i]])[0] for i in range(len(y_test))])

    attn_report = compute_classification_metrics(y_test, te_probs_a).to_dict()
    feat_report = compute_classification_metrics(y_test, te_probs_f).to_dict()
    dec_report = compute_classification_metrics(y_test, dec_probs).to_dict()

    # Missing-modality ablation across all 7 non-empty subsets
    subsets = {
        "Facial Only (V)": [1.0, 0.0, 0.0],
        "Speech Only (A)": [0.0, 1.0, 0.0],
        "Text Only (T)": [0.0, 0.0, 1.0],
        "Facial + Speech (V+A)": [1.0, 1.0, 0.0],
        "Facial + Text (V+T)": [1.0, 0.0, 1.0],
        "Speech + Text (A+T)": [0.0, 1.0, 1.0],
        "All Modalities (V+A+T)": [1.0, 1.0, 1.0],
    }
    ablation: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for name, mask_vec in subsets.items():
            m = torch.tensor([mask_vec] * len(y_test), dtype=torch.float32)
            sub_logits, sub_w, _ = attn_net(ev_te, ea_te, et_te, m, c_te)
            sub_probs = F.softmax(sub_logits / temp_a, dim=1).numpy()
            rep = compute_classification_metrics(y_test, sub_probs)
            mean_w = sub_w.mean(dim=0).numpy()
            ablation[name] = {
                "accuracy": rep.accuracy,
                "macro_f1": rep.macro_f1,
                "roc_auc_macro": rep.roc_auc_macro,
                "ece": rep.ece,
                "mean_modality_weights": {
                    "facial": round(float(mean_w[0]), 4),
                    "speech": round(float(mean_w[1]), 4),
                    "text": round(float(mean_w[2]), 4),
                },
            }

    # Confidence-based selective prediction curve (risk-coverage analysis)
    max_confs = np.max(te_probs_a, axis=1)
    preds_a = np.argmax(te_probs_a, axis=1)
    rejection_curve: list[dict[str, float]] = []
    for thr in [0.0, 0.35, 0.50, 0.65, 0.75, 0.85]:
        kept = max_confs >= thr
        cov = float(np.mean(kept))
        sel_acc = float(np.mean(preds_a[kept] == y_test[kept])) if np.any(kept) else 0.0
        rejection_curve.append(
            {
                "threshold": thr,
                "coverage": round(cov, 4),
                "selective_accuracy": round(sel_acc, 4),
                "retained_samples": int(np.sum(kept)),
            }
        )

    return FusionBenchmarkOutput(
        attention_metrics=attn_report,
        feature_metrics=feat_report,
        decision_metrics=dec_report,
        missing_modality_ablation=ablation,
        confidence_rejection_curve=rejection_curve,
        train_seconds=round(time.perf_counter() - t0, 2),
    )
