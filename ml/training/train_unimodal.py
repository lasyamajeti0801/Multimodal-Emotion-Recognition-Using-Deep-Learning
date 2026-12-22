"""Unimodal training loops for FacialSEResNet, SpeechCNNBiLSTM, and TextBiGRUAttention."""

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

from datasets.validation import compute_class_weights
from ml.common.metrics import compute_classification_metrics
from ml.common.seed import set_global_seed
from ml.facial.model import FacialSEResNet
from ml.speech.model import SpeechCNNBiLSTM
from ml.text.model import TextBiGRUAttention
from ml.text.preprocessor import SimpleWordTokenizer
from ml.training.calibration import fit_temperature_scaling


@dataclass
class TrainResult:
    model_name: str
    dataset_name: str
    checkpoint_path: str
    epochs_run: int
    best_val_f1: float
    temperature: float
    train_seconds: float
    test_metrics: dict[str, Any]
    history: list[dict[str, float]]


def _train_torch_classifier(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    checkpoint_path: Path,
    model_name: str,
    dataset_name: str,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    extra_state: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[TrainResult, np.ndarray, np.ndarray]:
    set_global_seed(seed)
    device = torch.device("cpu")
    model = model.to(device)

    weights = torch.tensor(compute_class_weights(y_train.numpy()), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    best_val_f1 = -1.0
    best_state = None
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val.to(device)).cpu().numpy()
            val_probs = F.softmax(torch.tensor(val_logits), dim=1).numpy()
        val_report = compute_classification_metrics(y_val.numpy(), val_probs)
        avg_loss = total_loss / max(len(x_train), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_accuracy": val_report.accuracy,
                "val_macro_f1": val_report.macro_f1,
            }
        )
        if val_report.macro_f1 > best_val_f1:
            best_val_f1 = val_report.macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_logits_np = model(x_val.to(device)).cpu().numpy()
    temp = fit_temperature_scaling(val_logits_np, y_val.numpy())

    with torch.no_grad():
        test_logits_t = model(x_test.to(device))
        test_emb_t = model.encode(x_test.to(device))
        test_probs_np = F.softmax(test_logits_t / temp, dim=1).cpu().numpy()
        test_emb_np = test_emb_t.cpu().numpy()

    test_report = compute_classification_metrics(y_test.numpy(), test_probs_np)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "temperature": temp,
        "dataset_name": dataset_name,
        "test_accuracy": test_report.accuracy,
        "test_macro_f1": test_report.macro_f1,
    }
    if extra_state:
        payload.update(extra_state)
    torch.save(payload, checkpoint_path)

    elapsed = round(time.perf_counter() - t0, 2)
    result = TrainResult(
        model_name=model_name,
        dataset_name=dataset_name,
        checkpoint_path=str(checkpoint_path),
        epochs_run=epochs,
        best_val_f1=round(best_val_f1, 4),
        temperature=temp,
        train_seconds=elapsed,
        test_metrics=test_report.to_dict(),
        history=history,
    )
    return result, test_emb_np, test_probs_np


def train_facial_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    checkpoint_path: Path,
    dataset_name: str,
    epochs: int = 12,
    seed: int = 42,
) -> tuple[TrainResult, np.ndarray, np.ndarray]:
    """Train FacialSEResNet on (N, 1, 48, 48) tensors."""
    model = FacialSEResNet(in_channels=1, embedding_dim=128)
    return _train_torch_classifier(
        model=model,
        x_train=torch.tensor(x_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        x_val=torch.tensor(x_val, dtype=torch.float32),
        y_val=torch.tensor(y_val, dtype=torch.long),
        x_test=torch.tensor(x_test, dtype=torch.float32),
        y_test=torch.tensor(y_test, dtype=torch.long),
        checkpoint_path=checkpoint_path,
        model_name="FacialSEResNet (PyTorch)",
        dataset_name=dataset_name,
        epochs=epochs,
        batch_size=32,
        lr=1.5e-3,
        seed=seed,
    )


def train_speech_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    checkpoint_path: Path,
    dataset_name: str,
    epochs: int = 14,
    seed: int = 42,
) -> tuple[TrainResult, np.ndarray, np.ndarray]:
    """Train SpeechCNNBiLSTM on (N, F, T) acoustic feature tensors."""
    in_features = int(x_train.shape[1])
    model = SpeechCNNBiLSTM(in_features=in_features, embedding_dim=128)
    return _train_torch_classifier(
        model=model,
        x_train=torch.tensor(x_train, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        x_val=torch.tensor(x_val, dtype=torch.float32),
        y_val=torch.tensor(y_val, dtype=torch.long),
        x_test=torch.tensor(x_test, dtype=torch.float32),
        y_test=torch.tensor(y_test, dtype=torch.long),
        checkpoint_path=checkpoint_path,
        model_name="SpeechCNNBiLSTM (PyTorch)",
        dataset_name=dataset_name,
        epochs=epochs,
        batch_size=24,
        lr=1.2e-3,
        seed=seed,
    )


def train_text_model(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    test_texts: list[str],
    y_test: np.ndarray,
    checkpoint_path: Path,
    dataset_name: str,
    max_vocab: int = 8000,
    max_length: int = 96,
    epochs: int = 14,
    seed: int = 42,
) -> tuple[TrainResult, np.ndarray, np.ndarray]:
    """Fit SimpleWordTokenizer and train TextBiGRUAttention."""
    tokenizer = SimpleWordTokenizer.fit(train_texts, max_vocab=max_vocab, max_length=max_length)
    x_tr = torch.tensor([tokenizer.encode(t)[0] for t in train_texts], dtype=torch.long)
    x_va = torch.tensor([tokenizer.encode(t)[0] for t in val_texts], dtype=torch.long)
    x_te = torch.tensor([tokenizer.encode(t)[0] for t in test_texts], dtype=torch.long)

    model = TextBiGRUAttention(vocab_size=max(len(tokenizer.vocab), max_vocab), embedding_dim=128)
    return _train_torch_classifier(
        model=model,
        x_train=x_tr,
        y_train=torch.tensor(y_train, dtype=torch.long),
        x_val=x_va,
        y_val=torch.tensor(y_val, dtype=torch.long),
        x_test=x_te,
        y_test=torch.tensor(y_test, dtype=torch.long),
        checkpoint_path=checkpoint_path,
        model_name="TextBiGRUAttention (PyTorch)",
        dataset_name=dataset_name,
        epochs=epochs,
        batch_size=64,
        lr=2.0e-3,
        extra_state={"vocab": tokenizer.vocab},
        seed=seed,
    )
