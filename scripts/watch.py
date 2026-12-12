"""Live watch or record any trained CNN Flappy Bird RL agent."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pygame

from a2c.agent import A2CAgent
from a2c.config import A2CConfig
from common.env import FlappyVisionEnv
from common.recorder import evaluate_policy, record_gameplay_mp4
from common.utils import CHECKPOINTS_DIR, get_device
from d3qn.agent import D3QNAgent
from d3qn.config import D3QNConfig
from dqn.agent import DQNAgent
from dqn.config import DQNConfig
from ppo.agent import PPOAgent
from ppo.config import PPOConfig
from reinforce.agent import REINFORCEAgent
from reinforce.config import REINFORCEConfig


def load_policy(algo: str, checkpoint: str | None, device_str: str) -> tuple[Callable[[np.ndarray], int], str]:
    device = get_device(device_str)
    if algo == "random":
        rng = np.random.default_rng(42)
        return (lambda obs: int(rng.random() < 0.12)), "Random Baseline"

    ckpt = Path(checkpoint) if checkpoint else (CHECKPOINTS_DIR / algo / "best_model.pt")
    if algo == "dqn":
        cfg = DQNConfig()
        agent = DQNAgent(cfg, device)
        agent.load(ckpt)
        agent.q_net.eval()
        return agent.act_greedy, cfg.display_name
    if algo == "d3qn":
        cfg = D3QNConfig()
        agent = D3QNAgent(cfg, device)
        agent.load(ckpt)
        agent.q_net.eval()
        return agent.act_greedy, cfg.display_name
    if algo == "reinforce":
        cfg = REINFORCEConfig()
        agent = REINFORCEAgent(cfg, device)
        agent.load(ckpt)
        agent.policy.eval()
        return agent.act_greedy, cfg.display_name
    if algo == "a2c":
        cfg = A2CConfig()
        agent = A2CAgent(cfg, device)
        agent.load(ckpt)
        agent.net.eval()
        return agent.act_greedy, cfg.display_name
    if algo == "ppo":
        cfg = PPOConfig()
        agent = PPOAgent(cfg, device)
        agent.load(ckpt)
        agent.net.eval()
        return agent.act_greedy, cfg.display_name
    raise ValueError(f"Unknown algorithm: {algo}")


def watch_live(policy_fn: Callable[[np.ndarray], int], label: str, target_pipes: int, seed: int) -> None:
    os.environ.pop("SDL_VIDEODRIVER", None)
    os.environ.pop("SDL_AUDIODRIVER", None)
    pygame.init()
    env = FlappyVisionEnv(frame_skip=2, score_limit=target_pipes, capture_substeps=True, render_mode="human")
    screen = pygame.display.set_mode((288, 512))
    pygame.display.set_caption(f"Flappy Bird RL — {label}")
    clock = pygame.time.Clock()

    try:
        obs, _ = env.reset(seed=seed)
        done = False
        running = True
        while running and not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
            action = policy_fn(obs)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            for rgb, score in env.last_substep_frames:
                surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
                screen.blit(surf, (0, 0))
                pygame.display.set_caption(f"{label} | Pipes: {score}/{target_pipes}")
                pygame.display.flip()
                clock.tick(30)
        print(f"[{label}] Live run ended. Final Pipes: {info['score']}")
    finally:
        env.close()
        pygame.quit()


def main() -> None:
    p = argparse.ArgumentParser(description="Watch or record a trained Flappy Bird CNN RL agent")
    p.add_argument("--algo", required=True, choices=["dqn", "d3qn", "reinforce", "a2c", "ppo", "random"])
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--render", action="store_true", help="Open live Pygame window")
    p.add_argument("--record", action="store_true", help="Export MP4 recording")
    p.add_argument("--eval-episodes", type=int, default=0, help="Run N headless eval episodes")
    p.add_argument("--target-pipes", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    policy_fn, label = load_policy(args.algo, args.checkpoint, args.device)
    if args.eval_episodes > 0:
        print(evaluate_policy(policy_fn, num_episodes=args.eval_episodes, score_limit=max(250, args.target_pipes)))
    if args.record:
        vinfo = record_gameplay_mp4(policy_fn, args.algo, label, target_pipes=args.target_pipes, base_seed=args.seed)
        print("Recorded:", vinfo)
    if args.render:
        watch_live(policy_fn, label, target_pipes=args.target_pipes, seed=args.seed)


if __name__ == "__main__":
    main()
