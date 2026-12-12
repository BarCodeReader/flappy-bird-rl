"""Unified PPO (On-Policy) and D3QN (Off-Policy) iteration runners for Part 2 Advanced Flappy Bird."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from advanced.env import extract_adv_done_episodes, make_adv_vec_env
from advanced.logger import AdvancedIterationLogger
from advanced.networks import (
    CompactImpalaActorCritic,
    CompactImpalaDuelingQNetwork,
    ImpalaActorCritic,
    ImpalaDuelingQNetwork,
    NatureCNNActorCritic,
)
from advanced.recorder import evaluate_advanced_policy, record_advanced_mp4
from common.utils import (
    CHECKPOINTS_DIR,
    count_parameters,
    ensure_dir,
    format_duration,
    get_device,
    get_hardware_info,
    set_seed,
)


def _build_ppo_model(arch: str, frame_size: int, device: torch.device) -> nn.Module:
    if arch == "nature":
        return NatureCNNActorCritic(in_channels=12, feature_dim=512).to(device)
    if arch == "impala":
        return ImpalaActorCritic(in_channels=12, frame_size=frame_size, feature_dim=512).to(device)
    if arch == "impala_compact":
        return CompactImpalaActorCritic(in_channels=12, frame_size=frame_size, feature_dim=512).to(device)
    raise ValueError(f"Unknown arch: {arch}")


def run_ppo_iteration(
    *,
    version_id: str,
    title: str,
    subtitle: str,
    hypothesis: str,
    changes: list[str],
    arch: str,
    frame_size: int,
    total_steps: int,
    curriculum: list[tuple[int, float, float]],  # [(until_step, dual_prob, bomb_prob), ...]
    num_envs: int = 10,
    rollout_steps: int = 128,
    ppo_epochs: int = 4,
    num_minibatches: int = 5,
    lr: float = 2.5e-4,
    lr_end: float = 2.5e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.15,
    vf_coef: float = 0.5,
    ent_coef: float = 0.025,
    ent_coef_end: float = 0.004,
    banana_bonus_reward: float = 1.5,
    eval_interval: int = 50_000,
    eval_episodes: int = 8,
    final_eval_episodes: int = 12,
    early_stop_mean_pipes: float = 235.0,
    seed: int = 42,
    init_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train, evaluate (on 10% dual target distribution), and record an On-Policy PPO iteration."""
    set_seed(seed)
    device = get_device("auto")
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / "advanced" / version_id)
    best_path = ckpt_dir / "best_model.pt"
    latest_path = ckpt_dir / "latest_model.pt"

    # Spawn initial VectorEnv BEFORE initializing MPS tensors
    stage_idx = 0
    stage0 = curriculum[stage_idx]
    cur_until, cur_dual, cur_bomb = stage0[0], stage0[1], stage0[2]
    cur_colors = stage0[3] if len(stage0) > 3 else (0.50, 0.25, 0.25)
    vec_env = make_adv_vec_env(
        num_envs=num_envs,
        seed=seed,
        frame_size=frame_size,
        score_limit=400,
        dual_prob=cur_dual,
        bomb_prob=cur_bomb,
        color_probs=cur_colors,
        banana_bonus_reward=banana_bonus_reward,
        async_vec=True,
    )

    net = _build_ppo_model(arch, frame_size, device)
    if init_checkpoint and init_checkpoint.exists():
        ck = torch.load(init_checkpoint, map_location=device, weights_only=False)
        net.load_state_dict(ck["net"])
        print(f"[{version_id}] Warm-started weights from {init_checkpoint}")

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)

    cfg_dict = {
        "arch": arch,
        "frame_size": frame_size,
        "total_steps": total_steps,
        "curriculum": [
            {
                "until_step": s[0],
                "dual_prob": s[1],
                "bomb_prob": s[2],
                "color_probs": list(s[3]) if len(s) > 3 else [0.50, 0.25, 0.25],
            }
            for s in curriculum
        ],
        "num_envs": num_envs,
        "rollout_steps": rollout_steps,
        "ppo_epochs": ppo_epochs,
        "num_minibatches": num_minibatches,
        "lr": lr,
        "lr_end": lr_end,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "clip_coef": clip_coef,
        "ent_coef": ent_coef,
        "ent_coef_end": ent_coef_end,
        "banana_bonus_reward": banana_bonus_reward,
        "seed": seed,
    }
    arch_info = {
        "input_shape": [12, frame_size, frame_size],
        "backbone": (
            "Nature-DQN 3-Conv (8x8/4 -> 4x4/2 -> 3x3/1 -> 512-D)"
            if arch == "nature"
            else (
                "CoordConv(+2 XY) + 4-Stage Compact IMPALA ResNet (6x6) + LayerNorm -> 512-D"
                if arch == "impala_compact"
                else "CoordConv(+2 XY) + 3-Stage IMPALA ResNet (12x12) + LayerNorm -> 512-D"
            )
        ),
        "head": (
            "Shared 512-D -> Actor(2) + Critic(1)"
            if arch == "nature"
            else "Decoupled Towers: Actor(512->256->2) + Critic(512->256->1)"
        ),
        "trainable_params": count_parameters(net),
    }

    logger = AdvancedIterationLogger(
        version_id=version_id,
        title=title,
        subtitle=subtitle,
        paradigm="On-Policy (PPO)",
        hypothesis=hypothesis,
        changes=changes,
        config=cfg_dict,
        architecture=arch_info,
        hardware=get_hardware_info(device),
    )

    print(
        f"\n[{version_id}] {title} | Arch={arch} ({frame_size}px, {arch_info['trainable_params']:,} params) "
        f"| Steps={total_steps:,} | Stage 0: dual={cur_dual:.0%}, bomb={cur_bomb:.0%}",
        flush=True,
    )

    @torch.no_grad()
    def act_greedy(obs_single: np.ndarray) -> int:
        logits, _ = net(torch.as_tensor(obs_single, device=device).unsqueeze(0))
        return int(logits.argmax(dim=1).item())

    obs, _ = vec_env.reset()
    step = 0
    total_episodes = 0
    best_eval_pipes = -1.0
    next_log_step = 4_000
    next_eval_step = eval_interval
    target_streak = 0

    obs_buf = np.empty((rollout_steps, num_envs, 12, frame_size, frame_size), dtype=np.uint8)
    act_buf = np.empty((rollout_steps, num_envs), dtype=np.int64)
    logp_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
    rew_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
    done_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)
    val_buf = np.empty((rollout_steps, num_envs), dtype=np.float32)

    recent_ent: deque[float] = deque(maxlen=25)
    recent_vf: deque[float] = deque(maxlen=25)
    recent_kl: deque[float] = deque(maxlen=25)

    try:
        while step < total_steps:
            # Curriculum stage transition
            if stage_idx + 1 < len(curriculum) and step >= cur_until:
                stage_idx += 1
                st = curriculum[stage_idx]
                cur_until, cur_dual, cur_bomb = st[0], st[1], st[2]
                cur_colors = st[3] if len(st) > 3 else (0.50, 0.25, 0.25)
                vec_env.close()
                vec_env = make_adv_vec_env(
                    num_envs=num_envs,
                    seed=seed + stage_idx * 777,
                    frame_size=frame_size,
                    score_limit=400,
                    dual_prob=cur_dual,
                    bomb_prob=cur_bomb,
                    color_probs=cur_colors,
                    banana_bonus_reward=banana_bonus_reward,
                    async_vec=True,
                )
                obs, _ = vec_env.reset()
                print(
                    f"  >> [CURRICULUM {version_id}] step={step:,} -> Stage {stage_idx}: "
                    f"dual_prob={cur_dual:.0%}, bomb_prob={cur_bomb:.0%}, colors={cur_colors}",
                    flush=True,
                )

            # Collect rollout
            for t in range(rollout_steps):
                with torch.no_grad():
                    logits, values = net(torch.as_tensor(obs, device=device))
                    dist = Categorical(logits=logits)
                    actions_t = dist.sample()
                    logp_t = dist.log_prob(actions_t)
                actions = actions_t.cpu().numpy()
                next_obs, rewards, terminated, truncated, infos = vec_env.step(actions)

                step_rewards = rewards.astype(np.float32).copy()
                if np.any(truncated):
                    trunc_idx = np.where(np.logical_and(truncated, ~terminated))[0]
                    final_obs_arr = infos.get("final_obs")
                    if len(trunc_idx) > 0 and final_obs_arr is not None:
                        trunc_obs = np.stack([final_obs_arr[i] for i in trunc_idx], axis=0)
                        with torch.no_grad():
                            tv = net.get_value(torch.as_tensor(trunc_obs, device=device)).cpu().numpy()
                        step_rewards[trunc_idx] += gamma * tv

                obs_buf[t] = obs
                act_buf[t] = actions
                logp_buf[t] = logp_t.cpu().numpy()
                rew_buf[t] = step_rewards
                done_buf[t] = np.logical_or(terminated, truncated).astype(np.float32)
                val_buf[t] = values.cpu().numpy()

                obs = next_obs
                step += num_envs

                for ep in extract_adv_done_episodes(terminated, truncated, infos):
                    total_episodes += 1
                    logger.record_episode(ep)

            # GAE & PPO update
            progress = min(1.0, step / max(1, total_steps))
            cur_lr = lr + progress * (lr_end - lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            cur_ent = ent_coef + progress * (ent_coef_end - ent_coef)

            with torch.no_grad():
                next_val = net.get_value(torch.as_tensor(obs, device=device)).cpu().numpy()

            advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
            last_gae = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(rollout_steps)):
                nonterm = 1.0 - done_buf[t]
                nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * nv * nonterm - val_buf[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

            bs = rollout_steps * num_envs
            b_obs = obs_buf.reshape(bs, 12, frame_size, frame_size)
            b_act = act_buf.reshape(bs)
            b_logp = logp_buf.reshape(bs)
            b_adv = advantages.reshape(bs)
            b_ret = returns.reshape(bs)

            inds = np.arange(bs)
            ep_vf, ep_ent, ep_kl = [], [], []
            for _ in range(ppo_epochs):
                np.random.shuffle(inds)
                for mb_idx in np.array_split(inds, num_minibatches):
                    if len(mb_idx) < 2:
                        continue
                    mb_obs = torch.as_tensor(b_obs[mb_idx], device=device)
                    mb_act = torch.as_tensor(b_act[mb_idx], device=device)
                    mb_old_lp = torch.as_tensor(b_logp[mb_idx], device=device)
                    mb_adv = torch.as_tensor(b_adv[mb_idx], device=device)
                    mb_ret = torch.as_tensor(b_ret[mb_idx], device=device)
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)

                    logits, new_v = net(mb_obs)
                    dist = Categorical(logits=logits)
                    new_lp = dist.log_prob(mb_act)
                    entropy = dist.entropy().mean()

                    log_ratio = new_lp - mb_old_lp
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        kl = ((ratio - 1.0) - log_ratio).mean().item()

                    s1 = ratio * mb_adv
                    s2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * mb_adv
                    pg_loss = -torch.min(s1, s2).mean()
                    vf_loss = F.smooth_l1_loss(new_v, mb_ret)
                    loss = pg_loss + vf_coef * vf_loss - cur_ent * entropy

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()

                    ep_vf.append(float(vf_loss.item()))
                    ep_ent.append(float(entropy.item()))
                    ep_kl.append(float(kl))

            recent_vf.append(float(np.mean(ep_vf)))
            recent_ent.append(float(np.mean(ep_ent)))
            recent_kl.append(float(np.mean(ep_kl)))

            if step >= next_log_step:
                metrics = {
                    "entropy": float(np.mean(recent_ent)),
                    "value_loss": float(np.mean(recent_vf)),
                    "approx_kl": float(np.mean(recent_kl)),
                    "dual_prob": cur_dual,
                    "lr": cur_lr,
                }
                row = logger.log_train(step, total_episodes, metrics)
                print(
                    f"[{version_id}] step={step:>7,}/{total_steps:,} | ep={total_episodes:>5} | "
                    f"pipes25={row['mean_pipes_25']:>5.1f} | ban25={row['mean_bananas_25']:>4.1f} | "
                    f"max={row['max_train_pipes']:>4} | ent={metrics['entropy']:.3f} | "
                    f"vf={metrics['value_loss']:.3f} | dual={cur_dual:.0%} | t={format_duration(logger.elapsed)}",
                    flush=True,
                )
                next_log_step = step + 4_000

            if step >= next_eval_step:
                net.eval()
                ev = evaluate_advanced_policy(
                    act_greedy,
                    num_episodes=eval_episodes,
                    score_limit=250,
                    frame_size=frame_size,
                    dual_prob=0.10,  # ALWAYS evaluate on exact 10% target distribution
                    base_seed=6000,
                )
                net.train()
                logger.log_eval(step, total_episodes, ev)
                print(
                    f"  >> [EVAL {version_id}] step={step:,} | pipes={ev['mean_pipes']:.1f} ± {ev['std_pipes']:.1f} "
                    f"(max={ev['max_pipes']}) | ban={ev['mean_bananas']:.1f} ({ev['banana_collect_rate']*100:.0f}%) | "
                    f"bomb_avoid={ev['bomb_avoid_rate']*100:.0f}% | deaths={ev['death_causes']}",
                    flush=True,
                )
                if ev["mean_pipes"] >= best_eval_pipes:
                    best_eval_pipes = ev["mean_pipes"]
                    torch.save({"net": net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, best_path)
                torch.save({"net": net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, latest_path)
                logger.save_summary(total_steps=step, total_episodes=total_episodes, status="training")

                # Early stop only after reaching final curriculum stage
                if (
                    stage_idx == len(curriculum) - 1
                    and ev["mean_pipes"] >= early_stop_mean_pipes
                    and ev["min_pipes"] >= 200
                ):
                    target_streak += 1
                    if target_streak >= 2:
                        print(f"[{version_id}] Mastered 200+ pipes reliably on 10% dual target! Stopping early.", flush=True)
                        break
                else:
                    target_streak = 0

                next_eval_step = step + eval_interval
    finally:
        vec_env.close()

    if not best_path.exists():
        torch.save({"net": net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, best_path)

    # Final rigorous 12-episode evaluation + 200-pipe MP4 recording on best checkpoint
    ck = torch.load(best_path, map_location=device, weights_only=False)
    net.load_state_dict(ck["net"])
    net.eval()

    final_eval = evaluate_advanced_policy(
        act_greedy,
        num_episodes=final_eval_episodes,
        score_limit=250,
        frame_size=frame_size,
        dual_prob=0.10,
        base_seed=7000,
    )
    print(f"[{version_id}] FINAL 12-EP EVAL (10% dual target): {final_eval}", flush=True)

    video_info = record_advanced_mp4(
        act_greedy,
        slug=version_id,
        label=title,
        frame_size=frame_size,
        dual_prob=0.10,
        target_pipes=200,
        max_attempts=12,
        base_seed=7000,
    )
    print(f"[{version_id}] RECORDED MP4: {video_info}", flush=True)

    logger.save_summary(
        total_steps=step,
        total_episodes=total_episodes,
        final_eval=final_eval,
        video=video_info,
        status="completed",
    )
    return {"final_eval": final_eval, "video": video_info, "best_path": str(best_path)}


class _Uint8AdvBuffer:
    def __init__(self, capacity: int, frame_size: int) -> None:
        self.capacity = capacity
        self.obs = np.empty((capacity, 12, frame_size, frame_size), dtype=np.uint8)
        self.next_obs = np.empty((capacity, 12, frame_size, frame_size), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs, actions, rewards, next_obs, dones) -> None:
        for i in range(obs.shape[0]):
            self.obs[self.ptr] = obs[i]
            self.actions[self.ptr] = actions[i]
            self.rewards[self.ptr] = rewards[i]
            self.next_obs[self.ptr] = next_obs[i]
            self.dones[self.ptr] = float(dones[i])
            self.ptr = (self.ptr + 1) % self.capacity
            if self.size < self.capacity:
                self.size += 1

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
        )


def run_d3qn_iteration(
    *,
    version_id: str,
    title: str,
    subtitle: str,
    hypothesis: str,
    changes: list[str],
    frame_size: int = 96,
    total_steps: int = 300_000,
    curriculum: list[tuple[int, float, float]] | None = None,
    num_envs: int = 8,
    buffer_size: int = 45_000,
    batch_size: int = 64,
    learning_starts: int = 8_000,
    train_freq: int = 4,
    lr: float = 1.5e-4,
    lr_end: float = 3.0e-5,
    gamma: float = 0.99,
    tau: float = 0.005,
    eps_decay_steps: int = 100_000,
    eps_end: float = 0.04,
    banana_bonus_reward: float = 1.5,
    eval_interval: int = 30_000,
    eval_episodes: int = 8,
    final_eval_episodes: int = 12,
    seed: int = 909,
) -> dict[str, Any]:
    """Train, evaluate, and record the Final Off-Policy CoordConv-IMPALA D3QN counterpart."""
    set_seed(seed)
    device = get_device("auto")
    if curriculum is None:
        curriculum = [(150_000, 0.30, 0.65), (total_steps, 0.10, 0.65)]

    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / "advanced" / version_id)
    best_path = ckpt_dir / "best_model.pt"
    latest_path = ckpt_dir / "latest_model.pt"

    stage_idx = 0
    cur_until, cur_dual, cur_bomb = curriculum[stage_idx]
    vec_env = make_adv_vec_env(
        num_envs=num_envs,
        seed=seed,
        frame_size=frame_size,
        score_limit=400,
        dual_prob=cur_dual,
        bomb_prob=cur_bomb,
        banana_bonus_reward=banana_bonus_reward,
        async_vec=True,
    )

    q_net = CompactImpalaDuelingQNetwork(in_channels=12, frame_size=frame_size, feature_dim=512).to(device)
    target_net = CompactImpalaDuelingQNetwork(in_channels=12, frame_size=frame_size, feature_dim=512).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr, eps=1e-5)
    buf = _Uint8AdvBuffer(buffer_size, frame_size)

    cfg_dict = {
        "arch": "impala_dueling_double_dqn",
        "frame_size": frame_size,
        "total_steps": total_steps,
        "curriculum": [{"until_step": u, "dual_prob": d, "bomb_prob": b} for u, d, b in curriculum],
        "num_envs": num_envs,
        "buffer_size": buffer_size,
        "batch_size": batch_size,
        "lr": lr,
        "lr_end": lr_end,
        "gamma": gamma,
        "tau": tau,
        "eps_end": eps_end,
        "eps_decay_steps": eps_decay_steps,
        "banana_bonus_reward": banana_bonus_reward,
        "seed": seed,
    }
    arch_info = {
        "input_shape": [12, frame_size, frame_size],
        "backbone": "CoordConv(+2 XY) + 4-Stage Compact IMPALA ResNet (6x6) + LayerNorm -> 512-D",
        "head": "Dueling Double-Q: V(512->256->1) + A(512->256->2)",
        "trainable_params": count_parameters(q_net),
    }

    logger = AdvancedIterationLogger(
        version_id=version_id,
        title=title,
        subtitle=subtitle,
        paradigm="Off-Policy (D3QN)",
        hypothesis=hypothesis,
        changes=changes,
        config=cfg_dict,
        architecture=arch_info,
        hardware=get_hardware_info(device),
    )

    print(
        f"\n[{version_id}] {title} | Off-Policy IMPALA-D3QN ({frame_size}px, {arch_info['trainable_params']:,} params) "
        f"| Steps={total_steps:,}",
        flush=True,
    )

    @torch.no_grad()
    def act_greedy(obs_single: np.ndarray) -> int:
        q = q_net(torch.as_tensor(obs_single, device=device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    obs, _ = vec_env.reset()
    step = 0
    total_episodes = 0
    best_eval_pipes = -1.0
    next_log_step = 4_000
    next_eval_step = eval_interval
    recent_loss: deque[float] = deque(maxlen=100)
    recent_q: deque[float] = deque(maxlen=100)

    try:
        while step < total_steps:
            if stage_idx + 1 < len(curriculum) and step >= cur_until:
                stage_idx += 1
                cur_until, cur_dual, cur_bomb = curriculum[stage_idx]
                vec_env.close()
                vec_env = make_adv_vec_env(
                    num_envs=num_envs,
                    seed=seed + stage_idx * 777,
                    frame_size=frame_size,
                    score_limit=400,
                    dual_prob=cur_dual,
                    bomb_prob=cur_bomb,
                    banana_bonus_reward=banana_bonus_reward,
                    async_vec=True,
                )
                obs, _ = vec_env.reset()
                print(
                    f"  >> [CURRICULUM {version_id}] step={step:,} -> Stage {stage_idx}: "
                    f"dual_prob={cur_dual:.0%}, bomb_prob={cur_bomb:.0%}",
                    flush=True,
                )

            eps = 1.0 + min(1.0, step / max(1, eps_decay_steps)) * (eps_end - 1.0)
            with torch.no_grad():
                greedy = q_net(torch.as_tensor(obs, device=device)).argmax(dim=1).cpu().numpy()
            rand_mask = np.random.random(num_envs) < eps
            if np.any(rand_mask):
                rand_act = (np.random.random(num_envs) < 0.12).astype(np.int64)
                greedy[rand_mask] = rand_act[rand_mask]

            next_obs, rewards, terminated, truncated, infos = vec_env.step(greedy)
            real_next = next_obs.copy()
            has_fo = infos.get("_final_obs")
            fo_arr = infos.get("final_obs")
            if fo_arr is not None and has_fo is not None:
                for i in np.where(has_fo)[0]:
                    real_next[i] = fo_arr[i]

            buf.add_batch(obs, greedy, rewards.astype(np.float32), real_next, terminated.astype(np.float32))
            obs = next_obs
            step += num_envs

            for ep in extract_adv_done_episodes(terminated, truncated, infos):
                total_episodes += 1
                logger.record_episode(ep)

            if step >= learning_starts and buf.size >= batch_size:
                progress = min(1.0, step / max(1, total_steps))
                cur_lr = lr + progress * (lr_end - lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                n_up = max(1, num_envs // train_freq)
                for _ in range(n_up):
                    b_o, b_a, b_r, b_no, b_d = buf.sample(batch_size, device)
                    q_sa = q_net(b_o).gather(1, b_a.unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        best_a = q_net(b_no).argmax(dim=1, keepdim=True)
                        next_q = target_net(b_no).gather(1, best_a).squeeze(1)
                        target = b_r + gamma * (1.0 - b_d) * next_q
                    loss = F.smooth_l1_loss(q_sa, target)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
                    optimizer.step()
                    with torch.no_grad():
                        for pt, po in zip(target_net.parameters(), q_net.parameters()):
                            pt.data.lerp_(po.data, tau)
                    recent_loss.append(float(loss.item()))
                    recent_q.append(float(q_sa.mean().item()))

            if step >= next_log_step:
                metrics = {
                    "epsilon": eps,
                    "td_loss": float(np.mean(recent_loss)) if recent_loss else 0.0,
                    "mean_q": float(np.mean(recent_q)) if recent_q else 0.0,
                    "dual_prob": cur_dual,
                }
                row = logger.log_train(step, total_episodes, metrics)
                print(
                    f"[{version_id}] step={step:>7,}/{total_steps:,} | ep={total_episodes:>5} | "
                    f"pipes25={row['mean_pipes_25']:>5.1f} | ban25={row['mean_bananas_25']:>4.1f} | "
                    f"max={row['max_train_pipes']:>4} | eps={eps:.3f} | Q={metrics['mean_q']:>5.2f} | "
                    f"loss={metrics['td_loss']:.4f} | t={format_duration(logger.elapsed)}",
                    flush=True,
                )
                next_log_step = step + 4_000

            if step >= next_eval_step:
                q_net.eval()
                ev = evaluate_advanced_policy(
                    act_greedy,
                    num_episodes=eval_episodes,
                    score_limit=250,
                    frame_size=frame_size,
                    dual_prob=0.10,
                    base_seed=6000,
                )
                q_net.train()
                logger.log_eval(step, total_episodes, ev)
                print(
                    f"  >> [EVAL {version_id}] step={step:,} | pipes={ev['mean_pipes']:.1f} ± {ev['std_pipes']:.1f} "
                    f"(max={ev['max_pipes']}) | ban={ev['mean_bananas']:.1f} ({ev['banana_collect_rate']*100:.0f}%) | "
                    f"bomb_avoid={ev['bomb_avoid_rate']*100:.0f}% | deaths={ev['death_causes']}",
                    flush=True,
                )
                if ev["mean_pipes"] >= best_eval_pipes:
                    best_eval_pipes = ev["mean_pipes"]
                    torch.save({"q_net": q_net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, best_path)
                torch.save({"q_net": q_net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, latest_path)
                logger.save_summary(total_steps=step, total_episodes=total_episodes, status="training")
                next_eval_step = step + eval_interval
    finally:
        vec_env.close()

    if not best_path.exists():
        torch.save({"q_net": q_net.state_dict(), "step": step, "best_eval_pipes": best_eval_pipes, "config": cfg_dict}, best_path)

    ck = torch.load(best_path, map_location=device, weights_only=False)
    q_net.load_state_dict(ck["q_net"])
    q_net.eval()

    final_eval = evaluate_advanced_policy(
        act_greedy,
        num_episodes=final_eval_episodes,
        score_limit=250,
        frame_size=frame_size,
        dual_prob=0.10,
        base_seed=7000,
    )
    print(f"[{version_id}] FINAL 12-EP EVAL (10% dual target): {final_eval}", flush=True)

    video_info = record_advanced_mp4(
        act_greedy,
        slug=version_id,
        label=title,
        frame_size=frame_size,
        dual_prob=0.10,
        target_pipes=200,
        max_attempts=12,
        base_seed=7000,
    )
    print(f"[{version_id}] RECORDED MP4: {video_info}", flush=True)

    logger.save_summary(
        total_steps=step,
        total_episodes=total_episodes,
        final_eval=final_eval,
        video=video_info,
        status="completed",
    )
    return {"final_eval": final_eval, "video": video_info, "best_path": str(best_path)}
