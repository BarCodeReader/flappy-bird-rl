"""CNN-A2C Actor-Critic network and synchronous GAE update implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from a2c.config import A2CConfig
from common.cnn import FlappyCNNBackbone, orthogonal_init


class CNNActorCritic(nn.Module):
    """Shared 512-D CNN visual backbone with separate Policy (Actor) and Value (Critic) heads."""

    def __init__(
        self,
        in_channels: int = 4,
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


class A2CAgent:
    """On-Policy Advantage Actor-Critic with GAE and cosine/linear LR schedule."""

    def __init__(self, cfg: A2CConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.net = CNNActorCritic(
            cfg.in_channels, cfg.feature_dim, cfg.num_actions, cfg.init_flap_bias
        ).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    @torch.no_grad()
    def sample_actions_and_values(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, values = self.net(torch.as_tensor(obs_batch, device=self.device))
        dist = Categorical(logits=logits)
        actions = dist.sample()
        return actions.cpu().numpy(), values.cpu().numpy()

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        logits, _ = self.net(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(logits.argmax(dim=1).item())

    def update(
        self,
        obs_buf: np.ndarray,       # (T, N, 4, 84, 84) uint8
        act_buf: np.ndarray,       # (T, N) int64
        rew_buf: np.ndarray,       # (T, N) float32
        done_buf: np.ndarray,      # (T, N) float32 (1.0 if episode ended at step t)
        val_buf: np.ndarray,       # (T, N) float32
        next_obs: np.ndarray,      # (N, 4, 84, 84) uint8
        progress: float,           # 0.0 -> 1.0
    ) -> dict[str, float]:
        # Linear LR and entropy decay
        lr = max(self.cfg.lr * 0.1, self.cfg.lr * (1.0 - progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        ent_coef = self.cfg.ent_coef + progress * (self.cfg.ent_coef_end - self.cfg.ent_coef)

        with torch.no_grad():
            next_val = self.net.get_value(torch.as_tensor(next_obs, device=self.device)).cpu().numpy()

        t_steps, n_envs = rew_buf.shape
        advantages = np.zeros((t_steps, n_envs), dtype=np.float32)
        last_gae = np.zeros(n_envs, dtype=np.float32)

        for t in reversed(range(t_steps)):
            next_nonterminal = 1.0 - done_buf[t]
            next_values = next_val if t == t_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + self.cfg.gamma * next_values * next_nonterminal - val_buf[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae

        returns = advantages + val_buf

        # Flatten (T, N, ...) -> (T*N, ...)
        b_obs = torch.as_tensor(obs_buf.reshape(-1, *obs_buf.shape[2:]), device=self.device)
        b_act = torch.as_tensor(act_buf.reshape(-1), device=self.device)
        b_adv = torch.as_tensor(advantages.reshape(-1), device=self.device)
        b_ret = torch.as_tensor(returns.reshape(-1), device=self.device)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

        logits, values = self.net(b_obs)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(b_act)
        entropy = dist.entropy().mean()

        policy_loss = -(log_probs * b_adv).mean()
        value_loss = F.smooth_l1_loss(values, b_ret)
        loss = policy_loss + self.cfg.vf_coef * value_loss - ent_coef * entropy

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
            "lr": float(lr),
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.cfg.to_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: Path, load_optimizer: bool = False) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["net"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        return ckpt
