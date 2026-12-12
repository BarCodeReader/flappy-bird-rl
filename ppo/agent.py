"""CNN-PPO Actor-Critic network and clipped surrogate update implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from common.cnn import FlappyCNNBackbone, orthogonal_init
from ppo.config import PPOConfig


class PPOActorCritic(nn.Module):
    """Shared 512-D CNN visual backbone with Actor and Critic heads."""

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


class PPOAgent:
    """On-Policy Proximal Policy Optimization (PPO-Clip + GAE)."""

    def __init__(self, cfg: PPOConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.net = PPOActorCritic(
            cfg.in_channels, cfg.feature_dim, cfg.num_actions, cfg.init_flap_bias
        ).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    @torch.no_grad()
    def sample_actions(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits, values = self.net(torch.as_tensor(obs_batch, device=self.device))
        dist = Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), values.cpu().numpy()

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray) -> int:
        logits, _ = self.net(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(logits.argmax(dim=1).item())

    def update(
        self,
        obs_buf: np.ndarray,       # (T, N, 4, 84, 84) uint8
        act_buf: np.ndarray,       # (T, N) int64
        logp_buf: np.ndarray,      # (T, N) float32
        rew_buf: np.ndarray,       # (T, N) float32
        done_buf: np.ndarray,      # (T, N) float32
        val_buf: np.ndarray,       # (T, N) float32
        next_obs: np.ndarray,      # (N, 4, 84, 84) uint8
        progress: float,
    ) -> dict[str, float]:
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

        batch_size = t_steps * n_envs
        mb_size = max(1, batch_size // self.cfg.num_minibatches)

        b_obs = obs_buf.reshape(batch_size, *obs_buf.shape[2:])
        b_act = act_buf.reshape(batch_size)
        b_logp = logp_buf.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)

        pg_losses: list[float] = []
        vf_losses: list[float] = []
        entropies: list[float] = []
        clip_fracs: list[float] = []
        approx_kls: list[float] = []

        inds = np.arange(batch_size)
        for _ in range(self.cfg.ppo_epochs):
            np.random.shuffle(inds)
            for mb_idx in np.array_split(inds, self.cfg.num_minibatches):
                if len(mb_idx) < 2:
                    continue

                mb_obs = torch.as_tensor(b_obs[mb_idx], device=self.device)
                mb_act = torch.as_tensor(b_act[mb_idx], device=self.device)
                mb_old_logp = torch.as_tensor(b_logp[mb_idx], device=self.device)
                mb_adv = torch.as_tensor(b_adv[mb_idx], device=self.device)
                mb_ret = torch.as_tensor(b_ret[mb_idx], device=self.device)

                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                logits, new_val = self.net(mb_obs)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                log_ratio = new_logp - mb_old_logp
                ratio = log_ratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean().item()

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef) * mb_adv
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = F.smooth_l1_loss(new_val, mb_ret)

                loss = pg_loss + self.cfg.vf_coef * vf_loss - ent_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                entropies.append(float(entropy.item()))
                clip_fracs.append(float(clip_frac))
                approx_kls.append(float(approx_kl))

        return {
            "policy_loss": float(np.mean(pg_losses)),
            "value_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_frac": float(np.mean(clip_fracs)),
            "approx_kl": float(np.mean(approx_kls)),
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
