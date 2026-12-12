"""Structured experiment logging and milestone tracking for the benchmark."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from common.utils import RESULTS_DIR, ensure_dir


MILESTONE_THRESHOLDS = (10, 50, 100, 200)


class ExperimentLogger:
    """Writes streaming JSONL training logs and summary JSON for an algorithm."""

    def __init__(
        self,
        algo: str,
        display_name: str,
        category: str,
        description: str,
        config: dict[str, Any],
        architecture: dict[str, Any],
        hardware: dict[str, Any],
        resume: bool = False,
    ) -> None:
        self.algo = algo
        self.display_name = display_name
        self.category = category
        self.description = description
        self.config = config
        self.architecture = architecture
        self.hardware = hardware

        self.run_dir = ensure_dir(RESULTS_DIR / algo)
        self.log_path = self.run_dir / "train_log.jsonl"
        self.eval_path = self.run_dir / "eval_log.jsonl"
        self.summary_path = self.run_dir / "summary.json"

        self.start_time = time.time()
        self.time_offset = 0.0
        self.recent_scores: deque[float] = deque(maxlen=20)
        self.recent_rewards: deque[float] = deque(maxlen=20)
        self.recent_lengths: deque[int] = deque(maxlen=20)
        self.max_train_score: float = 0.0
        self.best_eval_score: float = 0.0
        self.milestones: dict[str, dict[str, Any] | None] = {
            str(t): None for t in MILESTONE_THRESHOLDS
        }

        if not resume:
            self.log_path.write_text("", encoding="utf-8")
            self.eval_path.write_text("", encoding="utf-8")
        elif self.summary_path.exists():
            try:
                old = json.loads(self.summary_path.read_text(encoding="utf-8"))
                self.time_offset = float(old.get("train_time_sec", 0.0))
                self.max_train_score = float(old.get("max_train_score", 0.0))
                self.best_eval_score = float(old.get("best_eval_score", 0.0))
                old_ms = old.get("milestones", {})
                for t in MILESTONE_THRESHOLDS:
                    if old_ms.get(str(t)) is not None:
                        self.milestones[str(t)] = old_ms[str(t)]
            except Exception:
                pass

    @property
    def elapsed(self) -> float:
        return self.time_offset + (time.time() - self.start_time)

    def _update_milestones(self, score: float, step: int, episode: int) -> None:
        wall = round(self.elapsed, 2)
        for t in MILESTONE_THRESHOLDS:
            key = str(t)
            if self.milestones[key] is None and score >= t:
                self.milestones[key] = {
                    "pipes": t,
                    "step": int(step),
                    "episode": int(episode),
                    "wall_time_sec": wall,
                }

    def record_episode(self, score: float, reward: float, length: int, step: int, episode: int) -> None:
        self.recent_scores.append(float(score))
        self.recent_rewards.append(float(reward))
        self.recent_lengths.append(int(length))
        if score > self.max_train_score:
            self.max_train_score = float(score)
        self._update_milestones(score, step, episode)

    def log_train(
        self,
        step: int,
        episode: int,
        metrics: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        mean_score = float(np.mean(self.recent_scores)) if self.recent_scores else 0.0
        mean_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
        mean_len = float(np.mean(self.recent_lengths)) if self.recent_lengths else 0.0
        entry = {
            "step": int(step),
            "episode": int(episode),
            "wall_time": round(self.elapsed, 2),
            "mean_score_20": round(mean_score, 3),
            "max_train_score": round(self.max_train_score, 3),
            "mean_reward_20": round(mean_reward, 3),
            "mean_length_20": round(mean_len, 2),
            "metrics": {k: round(float(v), 6) for k, v in (metrics or {}).items()},
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def log_eval(
        self,
        step: int,
        episode: int,
        scores: list[int],
        lengths: list[int],
    ) -> dict[str, Any]:
        mean_s = float(np.mean(scores)) if scores else 0.0
        std_s = float(np.std(scores)) if scores else 0.0
        max_s = int(max(scores)) if scores else 0
        min_s = int(min(scores)) if scores else 0
        mean_l = float(np.mean(lengths)) if lengths else 0.0

        if mean_s > self.best_eval_score:
            self.best_eval_score = mean_s
        self._update_milestones(max_s, step, episode)

        entry = {
            "step": int(step),
            "episode": int(episode),
            "wall_time": round(self.elapsed, 2),
            "eval_mean_score": round(mean_s, 3),
            "eval_std_score": round(std_s, 3),
            "eval_max_score": max_s,
            "eval_min_score": min_s,
            "eval_mean_length": round(mean_l, 2),
            "scores": [int(s) for s in scores],
        }
        with self.eval_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def save_summary(
        self,
        total_steps: int,
        total_episodes: int,
        final_eval: dict[str, Any] | None = None,
        video_info: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> Path:
        summary: dict[str, Any] = {}
        if self.summary_path.exists():
            try:
                summary = json.loads(self.summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}

        summary.update(
            {
                "algo": self.algo,
                "display_name": self.display_name,
                "category": self.category,
                "description": self.description,
                "status": status,
                "architecture": self.architecture,
                "config": self.config,
                "hardware": self.hardware,
                "total_steps": int(total_steps),
                "total_episodes": int(total_episodes),
                "train_time_sec": round(self.elapsed, 2),
                "max_train_score": round(self.max_train_score, 3),
                "best_eval_score": round(self.best_eval_score, 3),
                "milestones": self.milestones,
            }
        )
        if final_eval is not None:
            summary["final_eval"] = final_eval
        if video_info is not None:
            summary["video"] = video_info

        self.summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return self.summary_path


def update_summary_field(algo: str, updates: dict[str, Any]) -> Path:
    path = ensure_dir(RESULTS_DIR / algo) / "summary.json"
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data.update(updates)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
