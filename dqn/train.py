"""Training entry point for CNN-DQN (Off-Policy)."""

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
from dqn.agent import DQNAgent
from dqn.config import DQNConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CNN-DQN on Flappy Bird")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def train(cfg: DQNConfig, resume: bool = False) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    ckpt_dir = ensure_dir(CHECKPOINTS_DIR / cfg.algo)
    best_path = ckpt_dir / "best_model.pt"
    latest_path = ckpt_dir / "latest_model.pt"

    # Create vector env BEFORE touching MPS device so multiprocessing starts cleanly
    vec_env = make_vec_env(
        num_envs=cfg.num_envs,
        seed=cfg.seed,
        score_limit=cfg.train_score_limit,
        frame_skip=cfg.frame_skip,
        async_vec=True,
    )

    agent = DQNAgent(cfg, device)
    start_step = 0
    total_episodes = 0
    best_eval_mean = -1.0

    if resume and latest_path.exists():
        ckpt = agent.load(latest_path, load_optimizer=True)
        start_step = int(ckpt.get("step", 0))
        total_episodes = int(ckpt.get("episodes", 0))
        best_eval_mean = float(ckpt.get("best_eval_mean", -1.0))
        print(f"[DQN] Resumed from step={start_step:,}, episodes={total_episodes}, best_eval={best_eval_mean:.1f}")

    arch = {
        "input_shape": [cfg.in_channels, 84, 84],
        "cnn_feature_dim": cfg.feature_dim,
        "head": "Linear(512 -> 2) Q-Values",
        "trainable_params": count_parameters(agent.q_net),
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
    recent_losses: deque[float] = deque(maxlen=100)
    recent_qs: deque[float] = deque(maxlen=100)
    target_streak = 0

    try:
        while step < cfg.total_steps:
            eps = agent.epsilon_by_step(step)
            actions = agent.select_actions(obs, epsilon=eps)
            next_obs, rewards, terminated, truncated, infos = vec_env.step(actions)

            # Use true pre-reset final_obs for transitions where an env ended
            real_next_obs = next_obs.copy()
            has_final_obs = infos.get("_final_obs")
            final_obs_arr = infos.get("final_obs")
            if final_obs_arr is not None and has_final_obs is not None:
                for i in np.where(has_final_obs)[0]:
                    real_next_obs[i] = final_obs_arr[i]

            agent.buffer.add_batch(
                obs=obs,
                actions=actions,
                rewards=rewards.astype(np.float32),
                next_obs=real_next_obs,
                dones=terminated.astype(np.float32),  # bootstrap through score_limit truncation
            )
            obs = next_obs
            step += cfg.num_envs

            # Record completed episodes
            for ep in extract_done_episodes(terminated, truncated, infos):
                total_episodes += 1
                logger.record_episode(
                    score=ep["score"],
                    reward=ep["episode_reward"],
                    length=ep["episode_steps"],
                    step=step,
                    episode=total_episodes,
                )

            # Gradient updates with gentle LR decay to prevent late Q-drift
            if step >= cfg.learning_starts and agent.buffer.size >= cfg.batch_size:
                progress = min(1.0, step / max(1, cfg.total_steps))
                cur_lr = cfg.lr + progress * (cfg.lr_end - cfg.lr)
                for pg in agent.optimizer.param_groups:
                    pg["lr"] = cur_lr
                n_updates = max(1, cfg.num_envs // cfg.train_freq)
                for _ in range(n_updates):
                    stats = agent.update()
                    recent_losses.append(stats["td_loss"])
                    recent_qs.append(stats["mean_q"])

            # Periodic training log
            if step >= next_log_step:
                metrics = {
                    "epsilon": eps,
                    "td_loss": float(np.mean(recent_losses)) if recent_losses else 0.0,
                    "mean_q": float(np.mean(recent_qs)) if recent_qs else 0.0,
                    "buffer_size": float(agent.buffer.size),
                }
                entry = logger.log_train(step=step, episode=total_episodes, metrics=metrics)
                print(
                    f"[{cfg.display_name}] step={step:>7,}/{cfg.total_steps:,} | "
                    f"ep={total_episodes:>5} | score20={entry['mean_score_20']:>6.1f} | "
                    f"max={entry['max_train_score']:>5.0f} | eps={eps:.3f} | "
                    f"Q={metrics['mean_q']:>5.2f} | loss={metrics['td_loss']:.4f} | "
                    f"t={format_duration(logger.elapsed)}"
                )
                next_log_step = step + cfg.log_interval_steps

            # Periodic deterministic evaluation
            if step >= next_eval_step:
                agent.q_net.eval()
                ev = evaluate_policy(
                    agent.act_greedy,
                    num_episodes=cfg.eval_episodes,
                    score_limit=cfg.eval_score_limit,
                    base_seed=1000,
                    frame_skip=cfg.frame_skip,
                )
                agent.q_net.train()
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
                logger.save_summary(
                    total_steps=step,
                    total_episodes=total_episodes,
                    status="training",
                )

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
    cfg = DQNConfig()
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
