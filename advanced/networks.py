"""Progressive CNN architectures for Part 2 iterations (V0 Nature-CNN -> V1-V3 CoordConv IMPALA ResNet)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cnn import FlappyCNNBackbone, orthogonal_init


class NatureCNNActorCritic(nn.Module):
    """V0 Baseline: exact Part 1 Nature-DQN 3-layer CNN (12x84x84 -> 512-D) Actor-Critic."""

    def __init__(
        self,
        in_channels: int = 12,
        feature_dim: int = 512,
        num_actions: int = 2,
        init_flap_bias: float = -1.2,
    ) -> None:
        super().__init__()
        self.backbone = FlappyCNNBackbone(in_channels=in_channels, feature_dim=feature_dim)
        self.actor = orthogonal_init(nn.Linear(feature_dim, num_actions), gain=0.01)
        self.critic = orthogonal_init(nn.Linear(feature_dim, 1), gain=1.0)
        with torch.no_grad():
            self.actor.bias[0] = -init_flap_bias
            self.actor.bias[1] = init_flap_bias

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        return self.actor(feat), self.critic(feat).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.backbone(obs)).squeeze(-1)


class _ImpalaResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = orthogonal_init(nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1))
        self.conv2 = orthogonal_init(nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x)
        out = self.conv1(out)
        out = F.relu(out)
        out = self.conv2(out)
        return x + out


class _ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = orthogonal_init(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1))
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = _ImpalaResBlock(out_ch)
        self.res2 = _ImpalaResBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x


class CoordConvImpalaBackbone(nn.Module):
    """V1+ Vision Upgrade: CoordConv (normalized X, Y channels) + 3-stage IMPALA ResNet.

    - Preserves small-object edges (bombs, bananas) via 3x3 conv + MaxPool + residual skips
      instead of aggressive 8x8 stride-4 downsampling.
    - Appends explicit normalized (X, Y) coordinate grids so convolutions localize upper/lower
      channels, bird altitude, and hazards precisely.
    - Stabilizes features across Red/Blue/Green color shifts with LayerNorm.
    """

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.frame_size = frame_size
        self.feature_dim = feature_dim

        # Precompute fixed normalized CoordConv (X, Y) meshgrid in [-1, 1]
        ys = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, frame_size, 1).expand(1, 1, frame_size, frame_size)
        xs = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, 1, frame_size).expand(1, 1, frame_size, frame_size)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.stages = nn.Sequential(
            _ImpalaStage(in_channels + 2, 32),  # 96 -> 48
            _ImpalaStage(32, 64),               # 48 -> 24
            _ImpalaStage(64, 64),               # 24 -> 12
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        spatial = math.ceil(math.ceil(math.ceil(frame_size / 2) / 2) / 2)
        flat_dim = 64 * spatial * spatial  # 64 * 12 * 12 = 9216 for 96x96

        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(flat_dim, feature_dim)),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        x = obs.float().div_(255.0) if obs.dtype == torch.uint8 else obs.float()
        coords = self.coord_grid.expand(x.shape[0], -1, -1, -1)
        x = torch.cat([x, coords], dim=1)
        return self.fc(self.stages(x))


class ImpalaActorCritic(nn.Module):
    """V1/V2/V3 On-Policy Actor-Critic with CoordConv-IMPALA backbone and decoupled MLP towers."""

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_actions: int = 2,
        init_flap_bias: float = -1.2,
    ) -> None:
        super().__init__()
        self.backbone = CoordConvImpalaBackbone(
            in_channels=in_channels, frame_size=frame_size, feature_dim=feature_dim
        )
        self.actor_tower = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
        )
        self.actor_head = orthogonal_init(nn.Linear(hidden_dim, num_actions), gain=0.01)
        with torch.no_grad():
            self.actor_head.bias[0] = -init_flap_bias
            self.actor_head.bias[1] = init_flap_bias

        self.critic_tower = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
        )
        self.critic_head = orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        logits = self.actor_head(self.actor_tower(feat))
        value = self.critic_head(self.critic_tower(feat)).squeeze(-1)
        return logits, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs)
        return self.critic_head(self.critic_tower(feat)).squeeze(-1)


class ImpalaDuelingQNetwork(nn.Module):
    """V3 Off-Policy Counterpart: CoordConv-IMPALA Double + Dueling DQN network."""

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_actions: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = CoordConvImpalaBackbone(
            in_channels=in_channels, frame_size=frame_size, feature_dim=feature_dim
        )
        self.value_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )
        self.advantage_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(hidden_dim, num_actions), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs)
        v = self.value_stream(feat)
        a = self.advantage_stream(feat)
        return v + (a - a.mean(dim=1, keepdim=True))


class CoordConvImpalaCompactBackbone(nn.Module):
    """V2/V3 Upgraded Compact 4-Stage CoordConv-IMPALA ResNet (~1.6M params, 2.5x faster than V1).

    Adds a 4th downsampling residual stage (96 -> 48 -> 24 -> 12 -> 6) so the flattened spatial
    feature map is 64x6x6 = 2,304 instead of 9,216 — cutting parameter count by 3.3x, reducing
    overfitting across Red/Blue/Green pipe colors, and accelerating MPS training ~2.5x.
    """

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.frame_size = frame_size
        self.feature_dim = feature_dim

        ys = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, frame_size, 1).expand(1, 1, frame_size, frame_size)
        xs = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, 1, frame_size).expand(1, 1, frame_size, frame_size)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.stages = nn.Sequential(
            _ImpalaStage(in_channels + 2, 32),  # 96 -> 48
            _ImpalaStage(32, 64),               # 48 -> 24
            _ImpalaStage(64, 64),               # 24 -> 12
            _ImpalaStage(64, 64),               # 12 -> 6
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        spatial = frame_size
        for _ in range(4):
            spatial = math.ceil(spatial / 2)
        flat_dim = 64 * spatial * spatial  # 64 * 6 * 6 = 2304 for 96x96

        self.fc = nn.Sequential(
            orthogonal_init(nn.Linear(flat_dim, feature_dim)),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        x = obs.float().div_(255.0) if obs.dtype == torch.uint8 else obs.float()
        coords = self.coord_grid.expand(x.shape[0], -1, -1, -1)
        x = torch.cat([x, coords], dim=1)
        return self.fc(self.stages(x))


class CompactImpalaActorCritic(nn.Module):
    """V2/V3 On-Policy Actor-Critic using 4-Stage Compact CoordConv-IMPALA + decoupled towers."""

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_actions: int = 2,
        init_flap_bias: float = -1.2,
    ) -> None:
        super().__init__()
        self.backbone = CoordConvImpalaCompactBackbone(
            in_channels=in_channels, frame_size=frame_size, feature_dim=feature_dim
        )
        self.actor_tower = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
        )
        self.actor_head = orthogonal_init(nn.Linear(hidden_dim, num_actions), gain=0.01)
        with torch.no_grad():
            self.actor_head.bias[0] = -init_flap_bias
            self.actor_head.bias[1] = init_flap_bias

        self.critic_tower = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
        )
        self.critic_head = orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(obs)
        return self.actor_head(self.actor_tower(feat)), self.critic_head(self.critic_tower(feat)).squeeze(-1)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_tower(self.backbone(obs))).squeeze(-1)


class CompactImpalaDuelingQNetwork(nn.Module):
    """V3 Off-Policy Counterpart: 4-Stage Compact CoordConv-IMPALA Double + Dueling DQN."""

    def __init__(
        self,
        in_channels: int = 12,
        frame_size: int = 96,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        num_actions: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = CoordConvImpalaCompactBackbone(
            in_channels=in_channels, frame_size=frame_size, feature_dim=feature_dim
        )
        self.value_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )
        self.advantage_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, hidden_dim)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(hidden_dim, num_actions), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs)
        v = self.value_stream(feat)
        a = self.advantage_stream(feat)
        return v + (a - a.mean(dim=1, keepdim=True))

