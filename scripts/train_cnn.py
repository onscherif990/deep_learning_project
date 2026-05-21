"""Train CustomCNN on MNIST and save models/best_cnn.pt for the Streamlit app."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_mnist_loaders
from src.models import CustomCNN
from src.train import TrainConfig, build_optimizer, train_model


def main() -> None:
    model = CustomCNN(in_channels=1, num_classes=10, dropout=0.5)
    train_loader, val_loader = get_mnist_loaders(ROOT / "data", batch_size=128, num_workers=0)
    config = TrainConfig(epochs=12, patience=4)
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=1e-4)
    checkpoint = ROOT / "models" / "best_cnn.pt"
    train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        config=config,
        checkpoint_path=checkpoint,
    )
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
