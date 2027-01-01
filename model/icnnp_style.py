"""Opt-in float head for ICNNP-style repository-complexity experiments."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from model.cnnp import CNNP


MODEL_VARIANT_LABEL = "ICNNP-style, repository complexity target"
FEATURE_CHANNELS = 32


def repository_complexity_target(image: np.ndarray) -> np.ndarray:
    """Return the repository's four-neighbour complexity for interior pixels."""
    image = np.asarray(image)
    if image.ndim != 2 or min(image.shape) < 3:
        raise ValueError(f"Expected a 2-D grayscale image at least 3x3; got {image.shape}")
    if not np.issubdtype(image.dtype, np.integer):
        raise TypeError(f"Expected integer grayscale pixels; got {image.dtype}")
    if np.any(image < 0) or np.any(image > 255):
        raise ValueError("Grayscale pixels must be in [0, 255]")

    pixels = image.astype(np.int16, copy=False)
    left = pixels[1:-1, :-2]
    above = pixels[:-2, 1:-1]
    right = pixels[1:-1, 2:]
    below = pixels[2:, 1:-1]
    total = (
        np.abs(left - above)
        + np.abs(above - right)
        + np.abs(right - below)
        + np.abs(below - left)
    )
    return (total.astype(np.float32) / 4.0).astype(np.float32, copy=False)


class ComplexityHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(FEATURE_CHANNELS, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != FEATURE_CHANNELS:
            raise ValueError(
                f"Expected NCHW features with {FEATURE_CHANNELS} channels; "
                f"got {tuple(features.shape)}"
            )
        return self.layers(features)


class ICNNPStyle(nn.Module):
    """Frozen CNNP backbone with a trainable repository-complexity head."""

    def __init__(self, backbone: CNNP | None = None) -> None:
        super().__init__()
        self.backbone = backbone if backbone is not None else CNNP()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()
        self.complexity_head = ComplexityHead()

    def train(self, mode: bool = True) -> ICNNPStyle:
        super().train(mode)
        self.backbone.eval()
        return self

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out1 = self.backbone.conv1(images)
            out2 = self.backbone.conv2(images)
            out3 = self.backbone.conv3(images)
            summed = out1 + out2 + out3
            out4 = self.backbone.conv4(summed)
            return summed + out4

    def forward_with_features(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(images)
        with torch.no_grad():
            prediction = self.backbone.conv5(features)
        return prediction, features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.complexity_head(self.extract_features(images))
