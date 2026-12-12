"""Vision-based Flappy Bird Gymnasium wrapper (4x84x84 stacked pixel frames)."""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from PIL import Image


def _ensure_headless_sdl(render_mode: str | None) -> None:
    if render_mode != "human":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def preprocess_frame(
    rgb_frame: np.ndarray,
    frame_size: int = 84,
    crop_y: int = 404,
) -> np.ndarray:
    """Convert raw RGB frame (512, 288, 3) to cropped (3, 84, 84) uint8 RGB.

    RGB is preserved instead of grayscale because daytime Flappy Bird green pipes
    (luminance ~152) and cyan sky (luminance ~159) nearly vanish in grayscale,
    whereas RGB retains >150 levels of blue-channel contrast.
    """
    cropped = rgb_frame[:crop_y, :, :]
    img = Image.fromarray(cropped).resize(
        (frame_size, frame_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(img, dtype=np.uint8)  # (84, 84, 3)
    return np.transpose(arr, (2, 0, 1))    # (3, 84, 84)


class FlappyVisionEnv(gym.Env):
    """End-to-end pixel-based Flappy Bird environment for CNN Deep RL.

    - Renders the authentic daytime Flappy Bird RGB frame (512x288x3).
    - Crops the active sky/pipe area (404x288), converts to grayscale, resizes
      to 84x84, and stacks `frame_stack` (4) consecutive frames -> (4, 84, 84) uint8.
    - Applies Flappy-friendly action repeat (`frame_skip=2`): executes the chosen
      action on sub-step 1 and coasts (NOOP=0) on sub-step 2, preventing wasteful
      double-flaps while doubling visual temporal horizon and simulation throughput.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    def __init__(
        self,
        frame_size: int = 84,
        frame_stack: int = 4,
        frame_skip: int = 2,
        crop_y: int = 404,
        score_limit: int | None = 500,
        background: str | None = "day",
        render_mode: str = "rgb_array",
        capture_substeps: bool = False,
    ) -> None:
        super().__init__()
        _ensure_headless_sdl(render_mode)
        import flappy_bird_gymnasium  # noqa: F401 - registers FlappyBird-v0

        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.frame_skip = frame_skip
        self.crop_y = crop_y
        self.score_limit = score_limit
        self.render_mode = render_mode
        self.capture_substeps = capture_substeps

        # Always use rgb_array internally so we can extract CNN pixels cleanly.
        self._base_env = gym.make(
            "FlappyBird-v0",
            render_mode="rgb_array",
            use_lidar=False,
            background=background,
            audio_on=False,
            score_limit=score_limit,
        )
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(frame_stack * 3, frame_size, frame_size),
            dtype=np.uint8,
        )
        self._frames: deque[np.ndarray] = deque(maxlen=frame_stack)
        self.last_raw_frame: np.ndarray | None = None
        self.last_substep_frames: list[tuple[np.ndarray, int]] = []
        self._ep_steps = 0
        self._ep_reward = 0.0
        self._ep_score = 0

    def _get_obs(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, info = self._base_env.reset(seed=seed, options=options)
        raw = self._base_env.render()
        self.last_raw_frame = raw
        self.last_substep_frames = [(raw, int(info.get("score", 0)))] if self.capture_substeps else []
        proc = preprocess_frame(raw, self.frame_size, self.crop_y)
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(proc)
        self._ep_steps = 0
        self._ep_reward = 0.0
        self._ep_score = int(info.get("score", 0))
        return self._get_obs(), {
            "score": self._ep_score,
            "episode_steps": 0,
            "episode_reward": 0.0,
        }

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {"score": self._ep_score}
        self.last_substep_frames = []

        prev_score = self._ep_score
        touched_top = False
        for i in range(self.frame_skip):
            sub_action = action if i == 0 else 0
            _, r, term, trunc, info = self._base_env.step(sub_action)
            if float(r) < -0.25 and not term:
                touched_top = True
            self._ep_score = int(info.get("score", self._ep_score))
            if self.capture_substeps:
                sub_raw = self._base_env.render()
                self.last_substep_frames.append((sub_raw, self._ep_score))
                self.last_raw_frame = sub_raw
            if term or trunc:
                terminated = term
                truncated = trunc
                break

        # Pipe-centric dense reward shared uniformly across all 5 CNN algorithms:
        # prevents the "blind middle-height hover" local optimum while keeping dense signal.
        pipes_passed = max(0, self._ep_score - prev_score)
        if terminated:
            total_reward = -2.0
        else:
            total_reward = 0.05 + 2.0 * pipes_passed - (0.5 if touched_top else 0.0)

        if not self.capture_substeps:
            raw = self._base_env.render()
            self.last_raw_frame = raw
        else:
            raw = self.last_raw_frame  # already rendered on last substep

        proc = preprocess_frame(raw, self.frame_size, self.crop_y)
        self._frames.append(proc)

        self._ep_steps += 1
        self._ep_reward += total_reward

        out_info = {
            "score": self._ep_score,
            "episode_steps": self._ep_steps,
            "episode_reward": self._ep_reward,
        }
        return self._get_obs(), total_reward, terminated, truncated, out_info

    def render(self) -> np.ndarray | None:
        return self.last_raw_frame

    def close(self) -> None:
        self._base_env.close()


def make_env(
    seed: int = 42,
    score_limit: int | None = 500,
    frame_skip: int = 2,
    capture_substeps: bool = False,
) -> Callable[[], FlappyVisionEnv]:
    def _thunk() -> FlappyVisionEnv:
        env = FlappyVisionEnv(
            frame_size=84,
            frame_stack=4,
            frame_skip=frame_skip,
            score_limit=score_limit,
            capture_substeps=capture_substeps,
        )
        env.reset(seed=seed)
        return env

    return _thunk


def make_vec_env(
    num_envs: int,
    seed: int = 42,
    score_limit: int | None = 500,
    frame_skip: int = 2,
    async_vec: bool = True,
) -> gym.vector.VectorEnv:
    fns = [
        make_env(seed=seed + i * 101, score_limit=score_limit, frame_skip=frame_skip)
        for i in range(num_envs)
    ]
    if async_vec and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def extract_done_episodes(
    terminated: np.ndarray,
    truncated: np.ndarray,
    infos: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract finished episode stats from Gymnasium 1.x SAME_STEP VectorEnv infos."""
    done_mask = np.logical_or(terminated, truncated)
    if not np.any(done_mask):
        return []
    episodes: list[dict[str, Any]] = []
    final_info = infos.get("final_info")
    has_final = infos.get("_final_info")
    for idx in np.where(done_mask)[0]:
        if isinstance(final_info, dict) and has_final is not None and has_final[idx]:
            score = int(final_info["score"][idx])
            ep_steps = int(final_info["episode_steps"][idx])
            ep_reward = float(final_info["episode_reward"][idx])
        else:
            score = int(infos["score"][idx]) if "score" in infos else 0
            ep_steps = int(infos["episode_steps"][idx]) if "episode_steps" in infos else 0
            ep_reward = float(infos["episode_reward"][idx]) if "episode_reward" in infos else 0.0
        episodes.append(
            {
                "env_idx": int(idx),
                "score": score,
                "episode_steps": ep_steps,
                "episode_reward": ep_reward,
                "terminated": bool(terminated[idx]),
                "truncated": bool(truncated[idx]),
            }
        )
    return episodes

