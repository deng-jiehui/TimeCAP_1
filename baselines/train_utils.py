from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baselines.common import classification_metrics


class TimeArrayDataset(Dataset):
    def __init__(self, x_time: np.ndarray, y: np.ndarray) -> None:
        self.x_time = torch.tensor(x_time, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        return self.x_time[idx], self.y[idx]


def make_loader(x_time: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(TimeArrayDataset(x_time, y), batch_size=batch_size, shuffle=shuffle)


@dataclass
class TrainResult:
    best_state: dict
    best_val_metrics: dict
    history: list[dict]


@torch.no_grad()
def evaluate_classifier(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits = []
    all_targets = []
    for batch_x, batch_y in loader:
        logits = model(batch_x.to(device))
        all_logits.append(logits.cpu())
        all_targets.append(batch_y.cpu())

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0).numpy()
    prob = torch.softmax(logits, dim=1).numpy()
    pred = prob.argmax(axis=1)
    metrics = classification_metrics(targets, pred, prob)
    return metrics, targets, pred, prob


def fit_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
) -> TrainResult:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics = {"f1_macro": -1.0}
    wait = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        train_loss = float(np.mean(losses)) if losses else float("nan")
        val_metrics, _, _, _ = evaluate_classifier(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_f1_macro": val_metrics["f1_macro"],
                "val_f1_micro": val_metrics["f1_micro"],
            }
        )

        if val_metrics["f1_macro"] > best_val_metrics["f1_macro"]:
            best_state = copy.deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    return TrainResult(best_state=best_state, best_val_metrics=best_val_metrics, history=history)

