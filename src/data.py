"""Dataset loading, preprocessing, and augmentation for MNIST and SVHN."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms


DatasetName = Literal["mnist", "svhn", "combined"]


def _mnist_transforms(train: bool, augment: bool) -> transforms.Compose:
    """Build MNIST transforms with optional augmentation."""
    tfms: list = [transforms.Resize((28, 28))]

    if train and augment:
        tfms.extend(
            [
                transforms.RandomRotation(15),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            ]
        )

    tfms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    if train and augment:
        tfms.append(transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)))

    return transforms.Compose(tfms)


def _svhn_transforms(train: bool, augment: bool, grayscale: bool = True) -> transforms.Compose:
    """Convert SVHN to 28×28 grayscale to align with MNIST pipeline."""
    tfms: list = []

    if grayscale:
        tfms.append(transforms.Grayscale(num_output_channels=1))

    tfms.append(transforms.Resize((28, 28)))

    if train and augment:
        tfms.extend(
            [
                transforms.RandomRotation(10),
                transforms.RandomHorizontalFlip(p=0.1),
            ]
        )

    tfms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    if train and augment:
        # Lightweight noise augmentation via tensor jitter.
        tfms.append(
            transforms.Lambda(
                lambda x: torch.clamp(x + torch.randn_like(x) * 0.05, 0.0, 1.0)
            )
        )

    return transforms.Compose(tfms)


def get_mnist_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    augment: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Download MNIST and return train/validation DataLoaders."""
    root = Path(data_dir)
    train_set = datasets.MNIST(
        root=root,
        train=True,
        download=True,
        transform=_mnist_transforms(train=True, augment=augment),
    )
    test_set = datasets.MNIST(
        root=root,
        train=False,
        download=True,
        transform=_mnist_transforms(train=False, augment=False),
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def get_svhn_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    augment: bool = True,
    max_train_samples: int | None = 15000,
) -> tuple[DataLoader, DataLoader]:
    """Download SVHN (cropped digits) and return train/test DataLoaders."""
    root = Path(data_dir)
    train_set = datasets.SVHN(
        root=root,
        split="train",
        download=True,
        transform=_svhn_transforms(train=True, augment=augment),
    )
    test_set = datasets.SVHN(
        root=root,
        split="test",
        download=True,
        transform=_svhn_transforms(train=False, augment=False),
    )

    if max_train_samples is not None and max_train_samples < len(train_set):
        indices = torch.randperm(len(train_set))[:max_train_samples].tolist()
        train_set = Subset(train_set, indices)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


def get_combined_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    augment: bool = True,
    svhn_max_train: int | None = 10000,
) -> tuple[DataLoader, DataLoader]:
    """Combine MNIST and SVHN training sets for robust digit recognition."""
    root = Path(data_dir)

    mnist_train = datasets.MNIST(
        root=root,
        train=True,
        download=True,
        transform=_mnist_transforms(train=True, augment=augment),
    )
    svhn_train = datasets.SVHN(
        root=root,
        split="train",
        download=True,
        transform=_svhn_transforms(train=True, augment=augment),
    )
    if svhn_max_train is not None and svhn_max_train < len(svhn_train):
        idx = torch.randperm(len(svhn_train))[:svhn_max_train].tolist()
        svhn_train = Subset(svhn_train, idx)

    mnist_test = datasets.MNIST(
        root=root,
        train=False,
        download=True,
        transform=_mnist_transforms(train=False, augment=False),
    )
    svhn_test = datasets.SVHN(
        root=root,
        split="test",
        download=True,
        transform=_svhn_transforms(train=False, augment=False),
    )

    train_loader = DataLoader(
        ConcatDataset([mnist_train, svhn_train]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        ConcatDataset([mnist_test, svhn_test]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def get_loaders(
    dataset: DatasetName = "mnist",
    data_dir: str | Path = "data",
    batch_size: int = 128,
    num_workers: int = 0,
    augment: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Unified loader factory used across notebooks."""
    if dataset == "mnist":
        return get_mnist_loaders(data_dir, batch_size, num_workers, augment)
    if dataset == "svhn":
        return get_svhn_loaders(data_dir, batch_size, num_workers, augment)
    if dataset == "combined":
        return get_combined_loaders(data_dir, batch_size, num_workers, augment)
    raise ValueError(f"Unknown dataset: {dataset}")
