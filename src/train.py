"""Training utilities with early stopping, history tracking, and checkpointing."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    min_delta: float = 1e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False
        self.best_state: dict | None = None

    def step(self, val_loss: float, model: nn.Module) -> None:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer | None,
    device: str,
    train: bool = True,
) -> tuple[float, float]:
    """Run one train or validation epoch."""
    model.train() if train else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping helps prevent exploding gradients in deep nets.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module | None = None,
    config: TrainConfig | None = None,
    checkpoint_path: str | Path | None = None,
    verbose: bool = True,
) -> History:
    """Full training loop with validation and optional early stopping."""
    config = config or TrainConfig()
    device = config.device
    model.to(device)
    criterion = criterion or nn.CrossEntropyLoss()
    early_stop = EarlyStopping(patience=config.patience, min_delta=config.min_delta)
    history = History()

    if verbose:
        print(f"Training on {device} | params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device, train=False
        )

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.train_acc.append(train_acc)
        history.val_acc.append(val_acc)

        early_stop.step(val_loss, model)

        if verbose:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:02d}/{config.epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
                f"{elapsed:.1f}s"
            )

        if early_stop.should_stop:
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}.")
            break

    if early_stop.best_state is not None:
        model.load_state_dict(early_stop.best_state)

    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "history": history,
                "config": config,
            },
            path,
        )
        if verbose:
            print(f"Checkpoint saved to {path}")

    return history


def build_optimizer(
    model: nn.Module,
    name: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    momentum: float = 0.9,
) -> Optimizer:
    """Create SGD or Adam optimizer with optional L2 via weight_decay."""
    params = model.parameters()
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")
