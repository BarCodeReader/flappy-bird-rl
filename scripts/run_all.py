"""Run training, evaluation, MP4 recording, and report generation across algorithms."""

from __future__ import annotations

import argparse
import subprocess
import sys

ALL_ALGOS = ["ppo", "a2c", "d3qn", "dqn", "reinforce"]


def run_cmd(cmd: list[str]) -> None:
    print("\n>>> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Orchestrate all Flappy Bird CNN RL algorithms")
    p.add_argument("--algos", nargs="+", default=ALL_ALGOS, choices=ALL_ALGOS)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    p.add_argument("--target-pipes", type=int, default=200)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    py = sys.executable
    for algo in args.algos:
        if not args.skip_train:
            cmd = [py, "-m", f"{algo}.train"]
            if args.total_steps is not None:
                cmd += ["--total-steps", str(args.total_steps)]
            if args.resume:
                cmd += ["--resume"]
            run_cmd(cmd)
        if not args.skip_eval:
            cmd = [
                py,
                "-m",
                f"{algo}.eval",
                "--episodes",
                str(args.eval_episodes),
                "--target-pipes",
                str(args.target_pipes),
                "--record",
            ]
            run_cmd(cmd)

    if not args.skip_report:
        run_cmd([py, "-m", "scripts.build_report"])


if __name__ == "__main__":
    main()
