"""Structured iteration logger for Part 2 Advanced Flappy Bird experiments."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from common.utils import RESULTS_DIR, ensure_dir


class AdvancedIterationLogger:
    """Logs streaming training metrics, periodic 10%-dual target evals, and engineering notes."""

    def __init__(
        self,
        version_id: str,
        title: str,
        subtitle: str,
        paradigm: str,
        hypothesis: str,
        changes: list[str],
        config: dict[str, Any],
        architecture: dict[str, Any],
        hardware: dict[str, Any],
    ) -> None:
        self.version_id = version_id
        self.title = title
        self.subtitle = subtitle
        self.paradigm = paradigm
        self.hypothesis = hypothesis
        self.changes = changes
        self.config = config
        self.architecture = architecture
        self.hardware = hardware

        self.run_dir = ensure_dir(RESULTS_DIR / "advanced" / version_id)
        self.log_path = self.run_dir / "train_log.jsonl"
        self.eval_path = self.run_dir / "eval_log.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        self.log_path.write_text("", encoding="utf-8")
        self.eval_path.write_text("", encoding="utf-8")

        self.start_time = time.time()
        self.recent_pipes: deque[int] = deque(maxlen=25)
        self.recent_bananas: deque[int] = deque(maxlen=25)
        self.recent_total: deque[int] = deque(maxlen=25)
        self.recent_rewards: deque[float] = deque(maxlen=25)
        self.max_train_pipes = 0
        self.best_eval_pipes = 0.0

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    def record_episode(self, ep: dict[str, Any]) -> None:
        self.recent_pipes.append(int(ep["pipes"]))
        self.recent_bananas.append(int(ep["bananas"]))
        self.recent_total.append(int(ep["score"]))
        self.recent_rewards.append(float(ep["episode_reward"]))
        if ep["pipes"] > self.max_train_pipes:
            self.max_train_pipes = int(ep["pipes"])

    def log_train(self, step: int, episode: int, metrics: dict[str, float]) -> dict[str, Any]:
        entry = {
            "step": int(step),
            "episode": int(episode),
            "wall_time": round(self.elapsed, 2),
            "mean_pipes_25": round(float(np.mean(self.recent_pipes)), 2) if self.recent_pipes else 0.0,
            "mean_bananas_25": round(float(np.mean(self.recent_bananas)), 2) if self.recent_bananas else 0.0,
            "mean_total_25": round(float(np.mean(self.recent_total)), 2) if self.recent_total else 0.0,
            "mean_reward_25": round(float(np.mean(self.recent_rewards)), 2) if self.recent_rewards else 0.0,
            "max_train_pipes": int(self.max_train_pipes),
            "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def log_eval(self, step: int, episode: int, ev: dict[str, Any]) -> dict[str, Any]:
        if ev["mean_pipes"] > self.best_eval_pipes:
            self.best_eval_pipes = float(ev["mean_pipes"])
        entry = {
            "step": int(step),
            "episode": int(episode),
            "wall_time": round(self.elapsed, 2),
            "eval_mean_pipes": ev["mean_pipes"],
            "eval_std_pipes": ev["std_pipes"],
            "eval_max_pipes": ev["max_pipes"],
            "eval_min_pipes": ev["min_pipes"],
            "eval_mean_bananas": ev["mean_bananas"],
            "eval_mean_total": ev["mean_total_score"],
            "bomb_avoid_rate": ev["bomb_avoid_rate"],
            "banana_collect_rate": ev["banana_collect_rate"],
            "death_causes": ev["death_causes"],
        }
        with self.eval_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def save_summary(
        self,
        total_steps: int,
        total_episodes: int,
        final_eval: dict[str, Any] | None = None,
        video: dict[str, Any] | None = None,
        analysis: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> Path:
        data: dict[str, Any] = {}
        if self.summary_path.exists():
            try:
                data = json.loads(self.summary_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data.update(
            {
                "version_id": self.version_id,
                "title": self.title,
                "subtitle": self.subtitle,
                "paradigm": self.paradigm,
                "hypothesis": self.hypothesis,
                "changes": self.changes,
                "status": status,
                "architecture": self.architecture,
                "config": self.config,
                "hardware": self.hardware,
                "total_steps": int(total_steps),
                "total_episodes": int(total_episodes),
                "train_time_sec": round(self.elapsed, 2),
                "max_train_pipes": int(self.max_train_pipes),
                "best_eval_pipes": round(self.best_eval_pipes, 2),
            }
        )
        if final_eval is not None:
            data["final_eval"] = final_eval
        if video is not None:
            data["video"] = video
        if analysis is not None:
            data["analysis"] = analysis
        self.summary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.summary_path


def update_adv_summary(version_id: str, updates: dict[str, Any]) -> Path:
    path = ensure_dir(RESULTS_DIR / "advanced" / version_id) / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.update(updates)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
