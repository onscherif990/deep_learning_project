"""Evaluation metrics, confusion matrix, ROC curves, and visualization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


@dataclass
class EvalResult:
    accuracy: float
    f1_macro: float
    f1_weighted: float
    loss: float
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    report: str


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    criterion: nn.Module | None = None,
    num_classes: int = 10,
) -> EvalResult:
    """Compute classification metrics on a DataLoader."""
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []
    total_loss = 0.0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            probs = torch.softmax(outputs, dim=1)

            total_loss += loss.item() * images.size(0)
            total += labels.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    return EvalResult(
        accuracy=accuracy_score(y_true, y_pred),
        f1_macro=f1_score(y_true, y_pred, average="macro"),
        f1_weighted=f1_score(y_true, y_pred, average="weighted"),
        loss=total_loss / total,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        report=classification_report(y_true, y_pred, digits=4),
    )


def plot_learning_curves(history, save_path: str | Path | None = None) -> None:
    """Plot training/validation loss and accuracy curves."""
    epochs = range(1, len(history.train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history.train_loss, label="Train loss", marker="o")
    axes[0].plot(epochs, history.val_loss, label="Val loss", marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history.train_acc, label="Train acc", marker="o")
    axes[1].plot(epochs, history.val_acc, label="Val acc", marker="o")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str] | None = None,
    save_path: str | Path | None = None,
) -> None:
    """Plot a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    class_names = class_names or [str(i) for i in range(cm.shape[0])]

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_ovr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 10,
    save_path: str | Path | None = None,
) -> float:
    """Plot one-vs-rest ROC curves and return macro AUC."""
    y_true_bin = np.eye(num_classes)[y_true]
    plt.figure(figsize=(8, 6))
    aucs = []

    for c in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, c], y_prob[:, c])
        auc_c = roc_auc_score(y_true_bin[:, c], y_prob[:, c])
        aucs.append(auc_c)
        plt.plot(fpr, tpr, label=f"Digit {c} (AUC={auc_c:.3f})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"One-vs-Rest ROC (macro AUC={np.mean(aucs):.3f})")
    plt.legend(fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return float(np.mean(aucs))


def plot_misclassified(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    n_examples: int = 12,
    save_path: str | Path | None = None,
) -> None:
    """Visualize misclassified examples with true vs predicted labels."""
    model.eval()
    mistakes: list[tuple] = []

    with torch.no_grad():
        for images, labels in loader:
            images_dev = images.to(device)
            outputs = model(images_dev)
            preds = outputs.argmax(dim=1).cpu()
            probs = torch.softmax(outputs, dim=1).max(dim=1).values.cpu()

            for i in range(images.size(0)):
                if preds[i] != labels[i]:
                    mistakes.append((images[i], labels[i].item(), preds[i].item(), probs[i].item()))
                if len(mistakes) >= n_examples:
                    break
            if len(mistakes) >= n_examples:
                break

    if not mistakes:
        print("No misclassified samples found.")
        return

    cols = 4
    rows = int(np.ceil(len(mistakes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, (img, true_l, pred_l, conf) in zip(axes, mistakes):
        img_np = img.squeeze().numpy()
        ax.imshow(img_np, cmap="gray")
        ax.set_title(f"T:{true_l} P:{pred_l} ({conf:.2f})", fontsize=9)
        ax.axis("off")

    for ax in axes[len(mistakes) :]:
        ax.axis("off")

    plt.suptitle("Misclassified Examples", y=1.02)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def comparison_table(results: dict[str, EvalResult], param_counts: dict[str, int]) -> str:
    """Build a markdown comparison table for architecture results."""
    header = "| Model | Accuracy | F1 (macro) | F1 (weighted) | Val Loss | Params |\n"
    header += "|---|---:|---:|---:|---:|---:|\n"
    rows = []
    for name, res in results.items():
        rows.append(
            f"| {name} | {res.accuracy:.4f} | {res.f1_macro:.4f} | "
            f"{res.f1_weighted:.4f} | {res.loss:.4f} | {param_counts[name]:,} |"
        )
    return header + "\n".join(rows)
