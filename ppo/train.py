"""Training entry point for CNN-PPO (On-Policy Proximal Policy Optimization)."""

from __future__ import annotations

import argparse
from collections import deque

import numpy as np
import torch

from common.env import extract_done_episodes, make_vec_env
from common.logger import ExperimentLogger
from common.recorder import evaluate_policy
from common.utils import (
    CHECKPOINTS_DIR,
    count_parameters,
    ensure_dir,
    format_duration,
    get_device,
    get_hardware_info,
    set_seed,
)
from ppo.agent import PPOAgent
from ppo.config import PPOConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN-PPO on Flappy Bird")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def train(cfg: PPOConfig, resume: bool = False) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / cfg.algo)
    best_path = ckpt_dir / "best_model.pt"
    latest_path = ckpt_dir / "latest_model.pt"

    vec_env = make_vec_env(
        num_envs=cfg.num_envs,
        seed=cfg.seed,
        score_limit=cfg.train_score_limit,
        frame_skip=cfg.frame_skip,
        async_vec=True,
    )

    agent = PPOAgent(cfg, device)
    start_step = 0
    total_episodes = 0
    best_eval_mean = -1.0

    if resume and latest_path.exists():
        ckpt = agent.load(latest_path, load_optimizer=True)
        start_step = int(ckpt.get("step", 0))
        total_episodes = int(ckpt.get("episodes", 0))
        best_eval_mean = float(ckpt.get("best_eval_mean", -1.0))

    arch = {
        "input_shape": [cfg.in_channels, 84, 84],
        "cnn_feature_dim": cfg.feature_dim,
        "head": "Shared CNN -> Actor(512->2) + Critic(512->1)",
        "trainable_params": count_parameters(agent.net),
    }
    logger = ExperimentLogger(
        algo=cfg.algo,
        display_name=cfg.display_name,
        category=cfg.category,
        description=cfg.description,
        config=cfg.to_dict(),
        architecture=arch,
        hardware=get_hardware_info(device),
        resume=resume,
    )

    print(
        f"[{cfg.display_name}] Device={device} | Params={arch['trainable_params']:,} | "
        f"Envs={cfg.num_envs} | Rollout={cfg.rollout_steps} | Target Steps={cfg.total_steps:,}"
    )

    obs, _ = vec_env.reset()
    step = start_step
    next_log_step = start_step + cfg.log_interval_steps
    next_eval_step = start_step + cfg.eval_interval_steps

    obs_buf = np.empty((cfg.rollout_steps, cfg.num_envs, cfg.in_channels, 84, 84), dtype=np.uint8)
    act_buf = np.empty((cfg.rollout_steps, cfg.num_envs), dtype=np.int64)
    logp_buf = np.empty((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
    rew_buf = np.empty((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
    done_buf = np.empty((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)
    val_buf = np.empty((cfg.rollout_steps, cfg.num_envs), dtype=np.float32)

    recent_pg: deque[float] = deque(maxlen=30)
    recent_vf: deque[float] = deque(maxlen=30)
    recent_ent: deque[float] = deque(maxlen=30)
    recent_kl: deque[float] = deque(maxlen=30)
    target_streak = 0

    try:
        while step < cfg.total_steps:
            for t in range(cfg.rollout_steps):
                actions, log_probs, values = agent.sample_actions(obs)
                next_obs, rewards, terminated, truncated, infos = vec_env.step(actions)

                step_rewards = rewards.astype(np.float32).copy()
                if np.any(truncated) and not np.all(terminated[truncated]):
                    trunc_idx = np.where(np.logical_and(truncated, ~terminated))[0]
                    final_obs_arr = infos.get("final_obs")
                    if len(trunc_idx) > 0 and final_obs_arr is not None:
                        trunc_obs = np.stack([final_obs_arr[i] for i in trunc_idx], axis=0)
                        with torch.no_grad():
                            tv = agent.net.get_value(torch.as_tensor(trunc_obs, device=device)).cpu().numpy()
                        step_rewards[trunc_idx] += cfg.gamma * tv

                obs_buf[t] = obs
                act_buf[t] = actions
                logp_buf[t] = log_probs
                rew_buf[t] = step_rewards
                done_buf[t] = np.logical_or(terminated, truncated).astype(np.float32)
                val_buf[t] = values

                obs = next_obs
                step += cfg.num_envs

                for ep in extract_done_episodes(terminated, truncated, infos):
                    total_episodes += 1
                    logger.record_episode(
                        score=ep["score"],
                        reward=ep["episode_reward"],
                        length=ep["episode_steps"],
                        step=step,
                        episode=total_episodes,
                    )

            progress = min(1.0, step / max(1, cfg.total_steps))
            stats = agent.update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, obs, progress)
            recent_pg.append(stats["policy_loss"])
            recent_vf.append(stats["value_loss"])
            recent_ent.append(stats["entropy"])
            recent_kl.append(stats["approx_kl"])

            if step >= next_log_step:
                metrics = {
                    "policy_loss": float(np.mean(recent_pg)),
                    "value_loss": float(np.mean(recent_vf)),
                    "entropy": float(np.mean(recent_ent)),
                    "approx_kl": float(np.mean(recent_kl)),
                    "clip_frac": stats["clip_frac"],
                    "lr": stats["lr"],
                }
                entry = logger.log_train(step=step, episode=total_episodes, metrics=metrics)
                print(
                    f"[{cfg.display_name}] step={step:>7,}/{cfg.total_steps:,} | "
                    f"ep={total_episodes:>5} | score20={entry['mean_score_20']:>6.1f} | "
                    f"max={entry['max_train_score']:>5.0f} | ent={metrics['entropy']:.3f} | "
                    f"kl={metrics['approx_kl']:.4f} | vf={metrics['value_loss']:.4f} | "
                    f"t={format_duration(logger.elapsed)}"
                )
                next_log_step = step + cfg.log_interval_steps

            if step >= next_eval_step:
                agent.net.eval()
                ev = evaluate_policy(
                    agent.act_greedy,
                    num_episodes=cfg.eval_episodes,
                    score_limit=cfg.eval_score_limit,
                    base_seed=1000,
                    frame_skip=cfg.frame_skip,
                )
                agent.net.train()
                logger.log_eval(
                    step=step,
                    episode=total_episodes,
                    scores=ev["scores"],
                    lengths=[int(ev["mean_steps"])],
                )
                print(
                    f"  >> [EVAL {cfg.display_name}] step={step:,} | "
                    f"mean={ev['mean_score']:.1f} ± {ev['std_score']:.1f} | "
                    f"max={ev['max_score']} | scores={ev['scores']}"
                )
                if ev["mean_score"] >= best_eval_mean:
                    best_eval_mean = ev["mean_score"]
                    agent.save(
                        best_path,
                        {"step": step, "episodes": total_episodes, "best_eval_mean": best_eval_mean},
                    )
                agent.save(
                    latest_path,
                    {"step": step, "episodes": total_episodes, "best_eval_mean": best_eval_mean},
                )
                logger.save_summary(total_steps=step, total_episodes=total_episodes, status="training")

                if ev["mean_score"] >= cfg.early_stop_eval_mean and ev["min_score"] >= 200:
                    target_streak += 1
                    if target_streak >= cfg.early_stop_patience:
                        print(f"[{cfg.display_name}] Reached target 200+ pipes reliably! Stopping early.")
                        break
                else:
                    target_streak = 0

                next_eval_step = step + cfg.eval_interval_steps
    finally:
        vec_env.close()

    if not best_path.exists():
        agent.save(best_path, {"step": step, "episodes": total_episodes, "best_eval_mean": best_eval_mean})
    agent.save(latest_path, {"step": step, "episodes": total_episodes, "best_eval_mean": best_eval_mean})
    logger.save_summary(total_steps=step, total_episodes=total_episodes, status="trained")
    print(f"[{cfg.display_name}] Training finished in {format_duration(logger.elapsed)}. Best eval={best_eval_mean:.1f}")


if __name__ == "__main__":
    args = parse_args()
    cfg = PPOConfig()
    if args.total_steps is not None:
        cfg.total_steps = args.total_steps
    if args.num_envs is not None:
        cfg.num_envs = args.num_envs
    if args.eval_interval is not None:
        cfg.eval_interval_steps = args.eval_interval
    if args.device is not None:
        cfg.device = args.device
    if args.seed is not None:
        cfg.seed = args.seed
    train(cfg, resume=args.resume)
