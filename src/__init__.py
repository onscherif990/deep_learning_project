"""Digit Recognition — shared PyTorch utilities for training and inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "MLP",
    "CustomCNN",
    "build_resnet18",
    "get_mnist_loaders",
    "get_svhn_loaders",
    "get_combined_loaders",
]


def __getattr__(name: str):
    if name in ("MLP", "CustomCNN", "build_resnet18"):
        from .models import MLP, CustomCNN, build_resnet18

        return {"MLP": MLP, "CustomCNN": CustomCNN, "build_resnet18": build_resnet18}[name]
    if name in ("get_mnist_loaders", "get_svhn_loaders", "get_combined_loaders"):
        from .data import get_combined_loaders, get_mnist_loaders, get_svhn_loaders

        return {
            "get_mnist_loaders": get_mnist_loaders,
            "get_svhn_loaders": get_svhn_loaders,
            "get_combined_loaders": get_combined_loaders,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from .data import get_combined_loaders, get_mnist_loaders, get_svhn_loaders
    from .models import MLP, CustomCNN, build_resnet18
