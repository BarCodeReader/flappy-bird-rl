"""Training entry point for CNN-REINFORCE (On-Policy Monte Carlo)."""

from __future__ import annotations

import argparse
from collections import deque

import numpy as np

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
from reinforce.agent import REINFORCEAgent
from reinforce.config import REINFORCEConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN-REINFORCE on Flappy Bird")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def train(cfg: REINFORCEConfig, resume: bool = False) -> None:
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

    agent = REINFORCEAgent(cfg, device)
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
        "head": "Linear(512 -> 2) Policy Logits (No Critic)",
        "trainable_params": count_parameters(agent.policy),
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
        f"Envs={cfg.num_envs} | Target Steps={cfg.total_steps:,}"
    )

    obs, _ = vec_env.reset()
    step = start_step
    next_log_step = start_step + cfg.log_interval_steps
    next_eval_step = start_step + cfg.eval_interval_steps

    # Per-env active episode buffers
    env_obs: list[list[np.ndarray]] = [[] for _ in range(cfg.num_envs)]
    env_act: list[list[int]] = [[] for _ in range(cfg.num_envs)]
    env_rew: list[list[float]] = [[] for _ in range(cfg.num_envs)]
    completed_batch: list[tuple[list[np.ndarray], list[int], list[float]]] = []

    recent_pg: deque[float] = deque(maxlen=50)
    recent_ent: deque[float] = deque(maxlen=50)
    recent_ret: deque[float] = deque(maxlen=50)
    target_streak = 0

    try:
        while step < cfg.total_steps:
            actions = agent.sample_actions(obs)
            next_obs, rewards, terminated, truncated, infos = vec_env.step(actions)

            for i in range(cfg.num_envs):
                env_obs[i].append(obs[i].copy())
                env_act[i].append(int(actions[i]))
                env_rew[i].append(float(rewards[i]))

            done_eps = extract_done_episodes(terminated, truncated, infos)
            for ep in done_eps:
                idx = ep["env_idx"]
                completed_batch.append((env_obs[idx], env_act[idx], env_rew[idx]))
                env_obs[idx] = []
                env_act[idx] = []
                env_rew[idx] = []

                total_episodes += 1
                logger.record_episode(
                    score=ep["score"],
                    reward=ep["episode_reward"],
                    length=ep["episode_steps"],
                    step=step + cfg.num_envs,
                    episode=total_episodes,
                )

            obs = next_obs
            step += cfg.num_envs

            # On-policy update once enough complete episodes are collected
            if len(completed_batch) >= cfg.episodes_per_update:
                lr_frac = max(0.1, 1.0 - step / max(1, cfg.total_steps))
                stats = agent.update(completed_batch, lr_frac=lr_frac)
                completed_batch.clear()
                # Discard partial in-flight trajectories to keep updates strictly on-policy
                for i in range(cfg.num_envs):
                    env_obs[i].clear()
                    env_act[i].clear()
                    env_rew[i].clear()
                recent_pg.append(stats["policy_loss"])
                recent_ent.append(stats["entropy"])
                recent_ret.append(stats["mean_return"])

            if step >= next_log_step:
                metrics = {
                    "policy_loss": float(np.mean(recent_pg)) if recent_pg else 0.0,
                    "entropy": float(np.mean(recent_ent)) if recent_ent else 0.0,
                    "mean_return": float(np.mean(recent_ret)) if recent_ret else 0.0,
                }
                entry = logger.log_train(step=step, episode=total_episodes, metrics=metrics)
                print(
                    f"[{cfg.display_name}] step={step:>7,}/{cfg.total_steps:,} | "
                    f"ep={total_episodes:>5} | score20={entry['mean_score_20']:>6.1f} | "
                    f"max={entry['max_train_score']:>5.0f} | ent={metrics['entropy']:.3f} | "
                    f"ret={metrics['mean_return']:>6.2f} | t={format_duration(logger.elapsed)}"
                )
                next_log_step = step + cfg.log_interval_steps

            if step >= next_eval_step:
                agent.policy.eval()
                ev = evaluate_policy(
                    agent.act_greedy,
                    num_episodes=cfg.eval_episodes,
                    score_limit=cfg.eval_score_limit,
                    base_seed=1000,
                    frame_skip=cfg.frame_skip,
                )
                agent.policy.train()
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
    cfg = REINFORCEConfig()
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
