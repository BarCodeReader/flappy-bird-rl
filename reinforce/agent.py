"""CNN-REINFORCE policy network and Monte Carlo agent with EMA baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from common.cnn import FlappyCNNBackbone, orthogonal_init
from reinforce.config import REINFORCEConfig


class CNNPolicyNetwork(nn.Module):
    """512-D CNN visual encoder -> Categorical action logits."""

    def __init__(
        self,
        in_channels: int = 4,
        feature_dim: int = 512,
        num_actions: int = 2,
        init_flap_bias: float = -1.2,
    ) -> None:
        super().__init__()
        self.backbone = FlappyCNNBackbone(in_channels=in_channels, feature_dim=feature_dim)
        self.policy_head = orthogonal_init(nn.Linear(feature_dim, num_actions), gain=0.01)
        with torch.no_grad():
            self.policy_head.bias[0] = -init_flap_bias
            self.policy_head.bias[1] = init_flap_bias

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.backbone(obs))


class REINFORCEAgent:
    """On-Policy Monte Carlo REINFORCE with EMA baseline & return normalization."""

    def __init__(self, cfg: REINFORCEConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.policy = CNNPolicyNetwork(
            cfg.in_channels, cfg.feature_dim, cfg.num_actions, cfg.init_flap_bias
        ).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr, eps=1e-5)
        self.running_baseline: float = 0.0
        self.has_baseline: bool = False

    @torch.no_grad()
    def sample_actions(self, obs_batch: np.ndarray) -> np.ndarray:
        logits = self.policy(torch.as_tensor(obs_batch, device=self.device))
        dist = Categorical(logits=logits)
        return dist.sample().cpu().numpy()

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        logits = self.policy(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(logits.argmax(dim=1).item())

    def compute_mc_returns(self, rewards: list[float]) -> np.ndarray:
        g = 0.0
        returns = np.empty(len(rewards), dtype=np.float32)
        for t in reversed(range(len(rewards))):
            g = rewards[t] + self.cfg.gamma * g
            returns[t] = g
        return returns

    def update(
        self,
        episodes: list[tuple[list[np.ndarray], list[int], list[float]]],
        lr_frac: float = 1.0,
    ) -> dict[str, float]:
        for pg in self.optimizer.param_groups:
            pg["lr"] = max(self.cfg.lr * 0.1, self.cfg.lr * lr_frac)

        all_obs: list[np.ndarray] = []
        all_actions: list[int] = []
        all_returns: list[np.ndarray] = []

        for ep_obs, ep_act, ep_rew in episodes:
            if not ep_rew:
                continue
            rets = self.compute_mc_returns(ep_rew)
            all_obs.extend(ep_obs)
            all_actions.extend(ep_act)
            all_returns.append(rets)

        if not all_obs:
            return {"policy_loss": 0.0, "entropy": 0.0, "mean_return": 0.0}

        obs_arr = np.asarray(all_obs, dtype=np.uint8)
        act_arr = np.asarray(all_actions, dtype=np.int64)
        ret_arr = np.concatenate(all_returns).astype(np.float32)

        batch_mean = float(ret_arr.mean())
        if not self.has_baseline:
            self.running_baseline = batch_mean
            self.has_baseline = True
        else:
            m = self.cfg.baseline_momentum
            self.running_baseline = m * self.running_baseline + (1.0 - m) * batch_mean

        advantages = ret_arr - self.running_baseline
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Single exact on-policy gradient accumulated over microbatches
        n_total = len(act_arr)
        mb = self.cfg.microbatch_size
        self.optimizer.zero_grad(set_to_none=True)

        total_pg_loss = 0.0
        total_ent = 0.0
        for start in range(0, n_total, mb):
            end = min(start + mb, n_total)
            weight = (end - start) / n_total

            obs_t = torch.as_tensor(obs_arr[start:end], device=self.device)
            act_t = torch.as_tensor(act_arr[start:end], device=self.device)
            adv_t = torch.as_tensor(advantages[start:end], device=self.device)

            logits = self.policy(obs_t)
            dist = Categorical(logits=logits)
            log_prob = dist.log_prob(act_t)
            entropy = dist.entropy().mean()

            pg_loss = -(log_prob * adv_t).mean()
            loss = (pg_loss - self.cfg.ent_coef * entropy) * weight
            loss.backward()

            total_pg_loss += float(pg_loss.item()) * weight
            total_ent += float(entropy.item()) * weight

        nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": total_pg_loss,
            "entropy": total_ent,
            "mean_return": batch_mean,
            "baseline": float(self.running_baseline),
        }

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "running_baseline": self.running_baseline,
            "has_baseline": self.has_baseline,
            "config": self.cfg.to_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: Path, load_optimizer: bool = False) -> dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt["policy"])
        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.running_baseline = float(ckpt.get("running_baseline", 0.0))
        self.has_baseline = bool(ckpt.get("has_baseline", False))
        return ckpt
