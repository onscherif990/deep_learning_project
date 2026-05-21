"""Model architectures: MLP baseline, custom CNN, and ResNet-18 transfer learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Fully connected baseline for flattened 28×28 digit images."""

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        num_classes: int = 10,
        dropout: float = 0.3,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.activation_name = activation.lower()
        layers: list[nn.Module] = []
        prev = input_dim

        for hidden in hidden_dims:
            layers.extend([nn.Linear(prev, hidden), self._make_activation(), nn.Dropout(dropout)])
            prev = hidden

        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)

    def _make_activation(self) -> nn.Module:
        if self.activation_name == "relu":
            return nn.ReLU(inplace=True)
        if self.activation_name == "leakyrelu":
            return nn.LeakyReLU(0.1, inplace=True)
        if self.activation_name == "gelu":
            return nn.GELU()
        raise ValueError(f"Unsupported activation: {self.activation_name}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B, 1, H, W) or (B, H, W) tensors.
        if x.dim() == 4:
            x = x.view(x.size(0), -1)
        elif x.dim() == 3:
            x = x.view(x.size(0), -1)
        return self.network(x)


class CustomCNN(nn.Module):
    """Custom CNN with Conv2D, MaxPool, BatchNorm, and Dropout."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        dropout: float = 0.5,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.activation_name = activation.lower()

        self.features = nn.Sequential(
            self._conv_block(in_channels, 32),
            self._conv_block(32, 64),
            nn.MaxPool2d(2),
            self._conv_block(64, 128),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            self._make_activation(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def _make_activation(self) -> nn.Module:
        if self.activation_name == "relu":
            return nn.ReLU(inplace=True)
        if self.activation_name == "leakyrelu":
            return nn.LeakyReLU(0.1, inplace=True)
        if self.activation_name == "gelu":
            return nn.GELU()
        raise ValueError(f"Unsupported activation: {self.activation_name}")

    def _conv_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            self._make_activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(
    in_channels: int = 1,
    num_classes: int = 10,
    pretrained: bool = True,
) -> nn.Module:
    """Adapt ImageNet ResNet-18 for grayscale digit classification."""
    from torchvision import models

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if in_channels != 3:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        if pretrained and in_channels == 1:
            # Average RGB filters for grayscale transfer.
            with torch.no_grad():
                model.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
