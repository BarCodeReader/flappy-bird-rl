"""CNN Double + Dueling DQN (D3QN) network and agent implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cnn import FlappyCNNBackbone, orthogonal_init
from d3qn.config import D3QNConfig


class DuelingCNNQNetwork(nn.Module):
    """Dueling CNN Q-Network: 512-D visual features split into V(s) and A(s, a)."""

    def __init__(
        self,
        in_channels: int = 4,
        feature_dim: int = 512,
        dueling_hidden: int = 256,
        num_actions: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = FlappyCNNBackbone(in_channels=in_channels, feature_dim=feature_dim)
        self.value_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, dueling_hidden)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(dueling_hidden, 1), gain=1.0),
        )
        self.advantage_stream = nn.Sequential(
            orthogonal_init(nn.Linear(feature_dim, dueling_hidden)),
            nn.ReLU(inplace=True),
            orthogonal_init(nn.Linear(dueling_hidden, num_actions), gain=1.0),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(obs)
        val = self.value_stream(feat)
        adv = self.advantage_stream(feat)
        return val + (adv - adv.mean(dim=1, keepdim=True))


class Uint8ReplayBuffer:
    """Memory-efficient circular Replay Buffer storing (4, 84, 84) frames as uint8."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...] = (4, 84, 84)) -> None:
        self.capacity = capacity
        self.obs = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        n = obs.shape[0]
        for i in range(n):
            self.obs[self.ptr] = obs[i]
            self.actions[self.ptr] = actions[i]
            self.rewards[self.ptr] = rewards[i]
            self.next_obs[self.ptr] = next_obs[i]
            self.dones[self.ptr] = float(dones[i])
            self.ptr = (self.ptr + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
        )


class D3QNAgent:
    """Off-Policy Double + Dueling CNN-DQN with soft Polyak target updates."""

    def __init__(self, cfg: D3QNConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.q_net = DuelingCNNQNetwork(
            cfg.in_channels, cfg.feature_dim, cfg.dueling_hidden, cfg.num_actions
        ).to(device)
        self.target_net = DuelingCNNQNetwork(
            cfg.in_channels, cfg.feature_dim, cfg.dueling_hidden, cfg.num_actions
        ).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr, eps=1e-5)
        self.buffer = Uint8ReplayBuffer(cfg.buffer_size, (cfg.in_channels, 84, 84))
        self.grad_steps = 0

    def epsilon_by_step(self, step: int) -> float:
        frac = min(1.0, step / max(1, self.cfg.eps_decay_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def select_actions(self, obs_batch: np.ndarray, epsilon: float) -> np.ndarray:
        n = obs_batch.shape[0]
        q_vals = self.q_net(torch.as_tensor(obs_batch, device=self.device))
        greedy = q_vals.argmax(dim=1).cpu().numpy()
        if epsilon <= 0.0:
            return greedy
        rand_mask = np.random.random(n) < epsilon
        if np.any(rand_mask):
            rand_actions = (np.random.random(n) < self.cfg.explore_flap_prob).astype(np.int64)
            greedy[rand_mask] = rand_actions[rand_mask]
        return greedy

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        q_vals = self.q_net(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(q_vals.argmax(dim=1).item())

    def update(self) -> dict[str, float]:
        obs, actions, rewards, next_obs, dones = self.buffer.sample(self.cfg.batch_size, self.device)

        q_values = self.q_net(obs)
        q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: online net selects best action, target net evaluates its value
        with torch.no_grad():
            best_next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_obs).gather(1, best_next_actions).squeeze(1)
            target = rewards + self.cfg.gamma * (1.0 - dones) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        # Soft Polyak target update
        self.grad_steps += 1
        tau = self.cfg.tau
        with torch.no_grad():
            for p_targ, p_online in zip(self.target_net.parameters(), self.q_net.parameters()):
                p_targ.data.lerp_(p_online.data, tau)

        return {
            "td_loss": float(loss.item()),
            "mean_q": float(q_sa.mean().item()),
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "grad_steps": self.grad_steps,
            "config": self.cfg.to_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: Path, load_optimizer: bool = False) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(ckpt["q_net"])
        if "target_net" in ckpt:
            self.target_net.load_state_dict(ckpt["target_net"])
        else:
            self.target_net.load_state_dict(ckpt["q_net"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.grad_steps = int(ckpt.get("grad_steps", 0))
        return ckpt
