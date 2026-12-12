"""Evaluation and fixed 200-pipe MP4 recording for CNN-REINFORCE."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.logger import update_summary_field
from common.recorder import evaluate_policy, record_gameplay_mp4
from common.utils import CHECKPOINTS_DIR, get_device
from reinforce.agent import REINFORCEAgent
from reinforce.config import REINFORCEConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate & record CNN-REINFORCE on Flappy Bird")
    p.add_argument("--checkpoint", type=str, default=str(CHECKPOINTS_DIR / "reinforce" / "best_model.pt"))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--score-limit", type=int, default=250)
    p.add_argument("--record", action="store_true")
    p.add_argument("--target-pipes", type=int, default=200)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = REINFORCEConfig()
    device = get_device(args.device)
    agent = REINFORCEAgent(cfg, device)
    agent.load(Path(args.checkpoint))
    agent.policy.eval()

    ev = evaluate_policy(
        agent.act_greedy,
        num_episodes=args.episodes,
        score_limit=args.score_limit,
        base_seed=3000,
        frame_skip=cfg.frame_skip,
    )
    print(f"[{cfg.display_name}] Final Eval ({args.episodes} eps): {ev}")
    updates: dict = {"final_eval": ev, "status": "completed"}

    if args.record:
        vinfo = record_gameplay_mp4(
            agent.act_greedy,
            algo_slug=cfg.algo,
            algo_label=cfg.display_name,
            target_pipes=args.target_pipes,
            max_attempts=10,
            base_seed=4000,
            frame_skip=cfg.frame_skip,
        )
        print(f"[{cfg.display_name}] Recorded MP4: {vinfo}")
        updates["video"] = vinfo

    update_summary_field(cfg.algo, updates)


if __name__ == "__main__":
    main()
