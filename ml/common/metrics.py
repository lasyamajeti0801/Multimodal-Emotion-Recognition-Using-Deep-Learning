"""Evaluation metrics computation: Accuracy, P/R/F1, Confusion Matrix, ROC-AUC, ECE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from ml.common.taxonomy import EMOTION_LABELS, NUM_CLASSES


@dataclass
class ClassificationReportData:
    """Structured evaluation metrics computed from real predictions."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    ece: float
    brier_score: float
    roc_auc_macro: float | None
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    roc_curves: dict[str, dict[str, list[float]]]
    support_total: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted max-probabilities."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(round(ece, 6))


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[list[float]],
    labels: list[str] | None = None,
) -> ClassificationReportData:
    """Compute full classification, calibration, confusion matrix, and OvR ROC curves."""
    label_names = labels or EMOTION_LABELS
    n_classes = len(label_names)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_true_arr.ndim != 1:
        raise ValueError("y_true must be a 1D array of integer class indices.")
    if y_prob_arr.ndim != 2 or y_prob_arr.shape[1] != n_classes:
        raise ValueError(f"y_prob must have shape (N, {n_classes}).")

    # Ensure valid probability rows
    row_sums = np.clip(y_prob_arr.sum(axis=1, keepdims=True), 1e-12, None)
    y_prob_arr = y_prob_arr / row_sums
    y_pred_arr = np.argmax(y_prob_arr, axis=1)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_cls, r_cls, f1_cls, supp = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=list(range(n_classes)),
        zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(n_classes))).tolist()

    one_hot = np.eye(n_classes, dtype=np.float64)[y_true_arr]
    brier = float(np.mean(np.sum((y_prob_arr - one_hot) ** 2, axis=1)))
    ece = compute_ece(y_true_arr, y_prob_arr)

    per_class: dict[str, dict[str, float]] = {}
    roc_curves: dict[str, dict[str, list[float]]] = {}
    aucs: list[float] = []

    for idx, name in enumerate(label_names):
        y_bin = (y_true_arr == idx).astype(np.int64)
        cls_auc: float | None = None
        if 0 < int(np.sum(y_bin)) < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, y_prob_arr[:, idx])
            # Downsample curves cleanly to at most 40 points for UI responsiveness
            if len(fpr) > 40:
                indices = np.linspace(0, len(fpr) - 1, 40, dtype=int)
                fpr = fpr[indices]
                tpr = tpr[indices]
            cls_auc = float(roc_auc_score(y_bin, y_prob_arr[:, idx]))
            aucs.append(cls_auc)
            roc_curves[name] = {
                "fpr": [round(float(x), 4) for x in fpr],
                "tpr": [round(float(x), 4) for x in tpr],
                "auc": [round(cls_auc, 4)],
            }
        per_class[name] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(supp[idx]),
            "roc_auc": round(cls_auc, 4) if cls_auc is not None else 0.0,
        }

    roc_auc_macro = round(float(np.mean(aucs)), 4) if aucs else None

    return ClassificationReportData(
        accuracy=round(acc, 4),
        macro_precision=round(float(macro_p), 4),
        macro_recall=round(float(macro_r), 4),
        macro_f1=round(float(macro_f1), 4),
        weighted_f1=round(float(weighted_f1), 4),
        ece=round(ece, 4),
        brier_score=round(brier, 4),
        roc_auc_macro=roc_auc_macro,
        per_class=per_class,
        confusion_matrix=cm,
        roc_curves=roc_curves,
        support_total=int(len(y_true_arr)),
    )
