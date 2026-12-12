"""Shared CNN visual feature extractor for all vision-based Deep RL agents."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def orthogonal_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    return module


class FlappyCNNBackbone(nn.Module):
    """Nature-DQN style 3-layer CNN visual backbone.

    Accepts stacked frames of shape (B, C, 84, 84) as uint8 [0, 255] or float32 [0, 1],
    and extracts a rich high-dimensional visual feature vector (default 512-D >= 64-D).
    """

    def __init__(self, in_channels: int = 12, feature_dim: int = 512) -> None:
        super().__init__()
        if feature_dim < 64:
            raise ValueError(f"feature_dim must be >= 64, got {feature_dim}")
        self.in_channels = in_channels
        self.feature_dim = feature_dim

        self.conv = nn.Sequential(
            orthogonal_init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        # 84x84 -> 20x20 -> 9x9 -> 7x7 => 64 * 7 * 7 = 3136
        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(64 * 7 * 7, feature_dim)),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if obs.dtype == torch.uint8:
            x = obs.float().div_(255.0)
        else:
            x = obs.float()
            if x.max() > 1.5:
                x = x / 255.0
        return self.fc(self.conv(x))
