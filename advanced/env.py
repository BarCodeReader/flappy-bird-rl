"""Advanced Flappy Bird Pro visual environment for Part 2 RL iterations.

Mechanics:
- Colored pipes with dynamic speed effects:
    * Green (50%): Normal scroll speed (1.0x = 4.0 px/frame)
    * Red   (25%): Turbo speed-up      (1.4x = 5.6 px/frame)
    * Blue  (25%): Slow-mo decelerate  (0.7x = 2.8 px/frame)
- Three-segment dual-channel pipes (10% by default; configurable for curriculum):
    * Top + Middle divider + Bottom segments creating Upper & Lower passages.
    * Items spawn ONLY in dual-channel pipes:
        - Bomb   (instant death): occupies AT MOST 1 channel (guaranteed solvable).
        - Banana (+1 bonus score): occupies 1 or 2 channels (never overlaps a bomb).
- Standard single-channel pipes (90%): colored speed pipes with no items.
- Pure end-to-end RGB pixel observations: (12, frame_size, frame_size) uint8 (4x RGB stack).
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from PIL import Image

# Physics & geometry constants (aligned with classic 288x512 Flappy Bird)
SCREEN_W = 288
SCREEN_H = 512
GROUND_Y = 404
PIPE_W = 52
BASE_PIPE_VEL = 4.0
BIRD_X = 57
BIRD_W = 30
BIRD_H = 22
GRAVITY = 1.0
FLAP_VEL = -9.0
MAX_FALL_VEL = 10.0

SINGLE_GAP = 104
DUAL_GAP = 96
DUAL_MID_H = 54  # Upper 96 + Mid 54 + Lower 96 = 246 px span inside 404 px sky

SPEED_TABLE = {
    "normal": 1.0,
    "fast": 1.4,
    "slow": 0.7,
}

PIPE_PALETTES = {
    "green": {
        "body": (84, 186, 52),
        "light": (140, 232, 86),
        "dark": (46, 114, 28),
        "border": (28, 64, 18),
        "effect": "normal",
    },
    "red": {
        "body": (220, 48, 48),
        "light": (252, 128, 118),
        "dark": (146, 22, 22),
        "border": (84, 12, 12),
        "effect": "fast",
    },
    "blue": {
        "body": (44, 122, 232),
        "light": (122, 192, 255),
        "dark": (24, 68, 152),
        "border": (14, 42, 96),
        "effect": "slow",
    },
}


@dataclass
class ChannelItem:
    kind: str          # "banana" | "bomb"
    channel: int       # 0 = upper, 1 = lower
    center_y: float
    radius: float
    collected: bool = False


@dataclass
class PipeObstacle:
    x: float
    color: str         # "green" | "red" | "blue"
    is_dual: bool
    # Single-channel: gap_top -> gap_bottom
    gap_top: float = 150.0
    gap_bottom: float = 254.0
    # Dual-channel: upper [u_top, u_bot], middle [u_bot, l_top], lower [l_top, l_bot]
    u_top: float = 60.0
    u_bot: float = 156.0
    l_top: float = 210.0
    l_bot: float = 306.0
    items: list[ChannelItem] = field(default_factory=list)
    passed: bool = False


def _ensure_headless_sdl(render_mode: str | None) -> None:
    if render_mode != "human":
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        os.environ.setdefault("SDL_AUDIODRIVER", "dummy")


def preprocess_rgb_frame(
    rgb_frame: np.ndarray,
    frame_size: int = 84,
    crop_y: int = GROUND_Y,
) -> np.ndarray:
    """Crop playable sky (404x288) and resize to (3, frame_size, frame_size) uint8 RGB."""
    cropped = rgb_frame[:crop_y, :, :]
    img = Image.fromarray(cropped).resize(
        (frame_size, frame_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(img, dtype=np.uint8)
    return np.transpose(arr, (2, 0, 1))


class AdvancedFlappyEnv(gym.Env):
    """Custom Pygame Flappy Bird Pro environment with rich visual mechanics."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    def __init__(
        self,
        frame_size: int = 84,
        frame_stack: int = 4,
        frame_skip: int = 2,
        score_limit: int | None = 400,
        dual_prob: float = 0.10,
        bomb_prob: float = 0.65,
        color_probs: tuple[float, float, float] = (0.50, 0.25, 0.25),
        banana_bonus_reward: float = 1.5,
        pipe_pass_reward: float = 2.0,
        alive_reward: float = 0.05,
        crash_penalty: float = -2.0,
        bomb_penalty: float = -2.5,
        render_mode: str = "rgb_array",
        capture_substeps: bool = False,
    ) -> None:
        super().__init__()
        _ensure_headless_sdl(render_mode)
        import pygame

        self._pg = pygame
        if not pygame.get_init():
            pygame.init()

        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.frame_skip = frame_skip
        self.score_limit = score_limit
        self.dual_prob = dual_prob
        self.bomb_prob = bomb_prob
        self.color_probs = color_probs
        self.banana_bonus_reward = banana_bonus_reward
        self.pipe_pass_reward = pipe_pass_reward
        self.alive_reward = alive_reward
        self.crash_penalty = crash_penalty
        self.bomb_penalty = bomb_penalty
        self.render_mode = render_mode
        self.capture_substeps = capture_substeps

        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(frame_stack * 3, frame_size, frame_size),
            dtype=np.uint8,
        )

        self._surface = pygame.Surface((SCREEN_W, SCREEN_H))
        self._bg_surface = self._build_background_surface()
        self._rng = np.random.default_rng(42)

        self._frames: deque[np.ndarray] = deque(maxlen=frame_stack)
        self.last_raw_frame: np.ndarray | None = None
        self.last_substep_frames: list[dict[str, Any]] = []

        # Game state
        self._bird_y: float = 200.0
        self._bird_vel: float = 0.0
        self._bird_rot: float = 0.0
        self._ground_x: float = 0.0
        self._tick: int = 0
        self._speed_mode: str = "normal"
        self._speed_pipes_left: int = 0
        self._pipes: list[PipeObstacle] = []
        self._flash_timer: int = 0

        # Episode diagnostics
        self._ep_steps = 0
        self._ep_reward = 0.0
        self._pipes_passed = 0
        self._bananas_collected = 0
        self._dual_pipes_seen = 0
        self._bombs_seen = 0
        self._bombs_avoided = 0
        self._bananas_available = 0
        self._death_cause = "none"
        self._death_speed_mode = "normal"
        self._death_pipe_type = "none"

    def _build_background_surface(self):
        pg = self._pg
        surf = pg.Surface((SCREEN_W, SCREEN_H))
        # Classic daytime sky gradient
        for y in range(GROUND_Y):
            t = y / GROUND_Y
            r = int(72 + 28 * t)
            g = int(190 + 22 * t)
            b = int(208 + 14 * t)
            pg.draw.line(surf, (r, g, b), (0, y), (SCREEN_W, y))

        # Distant soft clouds
        cloud_color = (232, 248, 240)
        for cx, cy, rad in [(30, 326, 26), (72, 322, 32), (120, 328, 28), (176, 320, 34), (232, 326, 30), (275, 324, 24)]:
            pg.draw.circle(surf, cloud_color, (cx, cy), rad)
        pg.draw.rect(surf, cloud_color, (0, 328, SCREEN_W, 76))

        # Soft distant skyline silhouette
        skyline_color = (182, 226, 214)
        for bx, bw, bh in [(10, 26, 46), (44, 20, 34), (82, 30, 52), (138, 24, 38), (190, 28, 48), (242, 26, 40)]:
            pg.draw.rect(surf, skyline_color, (bx, GROUND_Y - 22 - bh, bw, bh))

        # Distant bushes
        bush_color = (116, 214, 110)
        for bx in range(0, SCREEN_W + 30, 32):
            pg.draw.circle(surf, bush_color, (bx, GROUND_Y - 10), 20)
        pg.draw.rect(surf, (94, 198, 92), (0, GROUND_Y - 12, SCREEN_W, 12))

        # Ground base
        pg.draw.rect(surf, (222, 214, 148), (0, GROUND_Y, SCREEN_W, SCREEN_H - GROUND_Y))
        return surf

    def _spawn_pipe(self, x_pos: float) -> PipeObstacle:
        # Color probabilities: default 50% green, 25% red (speed-up), 25% blue (slow-down)
        color = str(self._rng.choice(["green", "red", "blue"], p=self.color_probs))
        is_dual = bool(self._rng.random() < self.dual_prob)

        if not is_dual:
            gap_top = float(self._rng.integers(56, GROUND_Y - SINGLE_GAP - 56))
            return PipeObstacle(
                x=x_pos,
                color=color,
                is_dual=False,
                gap_top=gap_top,
                gap_bottom=gap_top + SINGLE_GAP,
            )

        # Three-segment dual-channel pipe (Upper gap + Mid divider + Lower gap)
        span = DUAL_GAP + DUAL_MID_H + DUAL_GAP  # 246 px
        u_top = float(self._rng.integers(34, GROUND_Y - span - 34))
        u_bot = u_top + DUAL_GAP
        l_top = u_bot + DUAL_MID_H
        l_bot = l_top + DUAL_GAP

        upper_cy = (u_top + u_bot) * 0.5
        lower_cy = (l_top + l_bot) * 0.5
        items: list[ChannelItem] = []

        # Strict item rules for dual-channel pipes:
        # - Bomb occupies AT MOST 1 channel (instant death, never blocks both!)
        # - Banana occupies 1 or 2 channels (+1 bonus score, never overlaps a bomb)
        has_bomb = bool(self._rng.random() < self.bomb_prob)
        if has_bomb:
            bomb_ch = int(self._rng.integers(0, 2))
            safe_ch = 1 - bomb_ch
            items.append(
                ChannelItem(
                    kind="bomb",
                    channel=bomb_ch,
                    center_y=upper_cy if bomb_ch == 0 else lower_cy,
                    radius=14.0,
                )
            )
            # Safe channel gets a banana 75% of the time
            if self._rng.random() < 0.75:
                items.append(
                    ChannelItem(
                        kind="banana",
                        channel=safe_ch,
                        center_y=upper_cy if safe_ch == 0 else lower_cy,
                        radius=14.0,
                    )
                )
        else:
            # No bomb: spawn banana in 1 channel (55%) or both 2 channels (45%)
            if self._rng.random() < 0.45:
                items.append(ChannelItem(kind="banana", channel=0, center_y=upper_cy, radius=14.0))
                items.append(ChannelItem(kind="banana", channel=1, center_y=lower_cy, radius=14.0))
            else:
                ban_ch = int(self._rng.integers(0, 2))
                items.append(
                    ChannelItem(
                        kind="banana",
                        channel=ban_ch,
                        center_y=upper_cy if ban_ch == 0 else lower_cy,
                        radius=14.0,
                    )
                )

        return PipeObstacle(
            x=x_pos,
            color=color,
            is_dual=True,
            u_top=u_top,
            u_bot=u_bot,
            l_top=l_top,
            l_bot=l_bot,
            items=items,
        )

    def _draw_pipe_segment(self, x: int, y_top: int, y_bot: int, palette: dict, cap_top: bool, cap_bot: bool) -> None:
        pg = self._pg
        h = y_bot - y_top
        if h <= 0:
            return
        body = palette["body"]
        light = palette["light"]
        dark = palette["dark"]
        border = palette["border"]

        # Main shaft
        pg.draw.rect(self._surface, body, (x + 2, y_top, PIPE_W - 4, h))
        pg.draw.rect(self._surface, light, (x + 7, y_top, 10, h))
        pg.draw.rect(self._surface, dark, (x + PIPE_W - 12, y_top, 9, h))
        pg.draw.rect(self._surface, border, (x + 2, y_top, PIPE_W - 4, h), 2)

        cap_h = min(18, h)
        if cap_top:
            pg.draw.rect(self._surface, body, (x - 2, y_top, PIPE_W + 4, cap_h))
            pg.draw.rect(self._surface, light, (x + 4, y_top + 2, 10, cap_h - 4))
            pg.draw.rect(self._surface, dark, (x + PIPE_W - 10, y_top + 2, 9, cap_h - 4))
            pg.draw.rect(self._surface, border, (x - 2, y_top, PIPE_W + 4, cap_h), 2)
        if cap_bot:
            by = y_bot - cap_h
            pg.draw.rect(self._surface, body, (x - 2, by, PIPE_W + 4, cap_h))
            pg.draw.rect(self._surface, light, (x + 4, by + 2, 10, cap_h - 4))
            pg.draw.rect(self._surface, dark, (x + PIPE_W - 10, by + 2, 9, cap_h - 4))
            pg.draw.rect(self._surface, border, (x - 2, by, PIPE_W + 4, cap_h), 2)

    def _draw_item(self, cx: int, cy: int, item: ChannelItem) -> None:
        pg = self._pg
        if item.kind == "bomb":
            # High-contrast black bomb with glowing animated red spark
            pg.draw.circle(self._surface, (18, 20, 26), (cx, cy + 2), 13)
            pg.draw.circle(self._surface, (235, 64, 52), (cx, cy + 2), 13, 2)
            pg.draw.circle(self._surface, (110, 118, 134), (cx - 4, cy - 2), 3)
            # Fuse & animated spark
            pg.draw.line(self._surface, (214, 178, 120), (cx + 3, cy - 9), (cx + 9, cy - 15), 2)
            spark_r = 5 if (self._tick // 3) % 2 == 0 else 3
            pg.draw.circle(self._surface, (255, 56, 36), (cx + 10, cy - 16), spark_r + 1)
            pg.draw.circle(self._surface, (255, 224, 64), (cx + 10, cy - 16), max(2, spark_r - 1))
            # Crisp red X emblem on bomb body for CNN recognition
            pg.draw.line(self._surface, (255, 72, 72), (cx - 5, cy - 3), (cx + 5, cy + 7), 2)
            pg.draw.line(self._surface, (255, 72, 72), (cx + 5, cy - 3), (cx - 5, cy + 7), 2)
        else:
            # High-contrast bright yellow curved banana with dark outline
            pts_outer = [
                (cx - 12, cy + 5),
                (cx - 5, cy + 10),
                (cx + 5, cy + 8),
                (cx + 12, cy - 2),
                (cx + 11, cy - 11),
                (cx + 5, cy - 6),
                (cx + 1, cy + 1),
                (cx - 7, cy + 2),
            ]
            pg.draw.polygon(self._surface, (255, 226, 28), pts_outer)
            pg.draw.polygon(self._surface, (132, 86, 12), pts_outer, 2)
            # Stem tip
            pg.draw.circle(self._surface, (92, 54, 12), (cx + 11, cy - 11), 3)
            # Gloss highlight
            pg.draw.line(self._surface, (255, 252, 184), (cx - 4, cy + 6), (cx + 5, cy + 1), 2)

    def _draw_bird(self) -> None:
        pg = self._pg
        cx = int(BIRD_X + BIRD_W / 2)
        cy = int(self._bird_y + BIRD_H / 2)
        # Subtle speed aura around bird when speed-modified
        if self._speed_mode == "fast":
            pg.draw.circle(self._surface, (255, 110, 90), (cx, cy), 17, 2)
            for dy in (-7, 0, 7):
                pg.draw.line(self._surface, (255, 180, 160), (cx - 28, cy + dy), (cx - 15, cy + dy), 2)
        elif self._speed_mode == "slow":
            pg.draw.circle(self._surface, (96, 188, 255), (cx, cy), 17, 2)

        # Body (bright orange-gold Flappy bird)
        body_rect = pg.Rect(int(BIRD_X), int(self._bird_y), BIRD_W, BIRD_H)
        pg.draw.ellipse(self._surface, (248, 178, 36), body_rect)
        pg.draw.ellipse(self._surface, (76, 42, 12), body_rect, 2)
        # Wing (animated flap)
        wing_dy = -3 if (self._tick // 3) % 2 == 0 else 2
        wing_rect = pg.Rect(int(BIRD_X + 4), int(self._bird_y + 8 + wing_dy), 13, 9)
        pg.draw.ellipse(self._surface, (255, 246, 210), wing_rect)
        pg.draw.ellipse(self._surface, (90, 56, 18), wing_rect, 1)
        # Eye
        pg.draw.circle(self._surface, (255, 255, 255), (int(BIRD_X + 21), int(self._bird_y + 7)), 5)
        pg.draw.circle(self._surface, (20, 20, 20), (int(BIRD_X + 23), int(self._bird_y + 7)), 2)
        # Beak
        beak = [(BIRD_X + 27, self._bird_y + 10), (BIRD_X + 35, self._bird_y + 13), (BIRD_X + 27, self._bird_y + 16)]
        pg.draw.polygon(self._surface, (242, 74, 34), beak)
        pg.draw.polygon(self._surface, (96, 24, 12), beak, 1)

    def _render_rgb(self) -> np.ndarray:
        pg = self._pg
        self._surface.blit(self._bg_surface, (0, 0))

        # Diegetic speed-mode sky strip (top 8px) so CNN directly perceives current speed state
        if self._speed_mode == "fast":
            pg.draw.rect(self._surface, (239, 68, 68), (0, 0, SCREEN_W, 8))
            for sx in range(0, SCREEN_W, 48):
                lx = (sx - (self._tick * 12) % 48)
                pg.draw.line(self._surface, (255, 210, 200), (lx, 18), (lx + 20, 18), 2)
        elif self._speed_mode == "slow":
            pg.draw.rect(self._surface, (59, 130, 246), (0, 0, SCREEN_W, 8))
            pg.draw.line(self._surface, (191, 219, 254), (0, 10), (SCREEN_W, 10), 2)
        else:
            pg.draw.rect(self._surface, (34, 197, 94), (0, 0, SCREEN_W // 2, 5))

        # Draw pipes & channel items
        for pipe in self._pipes:
            pal = PIPE_PALETTES[pipe.color]
            px = int(pipe.x)
            if not pipe.is_dual:
                self._draw_pipe_segment(px, 0, int(pipe.gap_top), pal, cap_top=False, cap_bot=True)
                self._draw_pipe_segment(px, int(pipe.gap_bottom), GROUND_Y, pal, cap_top=True, cap_bot=False)
            else:
                # 3-segment pipe: Top + Middle Divider + Bottom
                self._draw_pipe_segment(px, 0, int(pipe.u_top), pal, cap_top=False, cap_bot=True)
                self._draw_pipe_segment(px, int(pipe.u_bot), int(pipe.l_top), pal, cap_top=True, cap_bot=True)
                self._draw_pipe_segment(px, int(pipe.l_bot), GROUND_Y, pal, cap_top=True, cap_bot=False)
                # Draw items centered inside channels
                icx = int(pipe.x + PIPE_W * 0.5)
                for item in pipe.items:
                    if not item.collected:
                        self._draw_item(icx, int(item.center_y), item)

        # Scrolling striped grass strip at GROUND_Y
        pg.draw.rect(self._surface, (112, 208, 66), (0, GROUND_Y, SCREEN_W, 14))
        shift = int(self._ground_x) % 24
        for gx in range(-24, SCREEN_W + 24, 24):
            pg.draw.polygon(
                self._surface,
                (156, 232, 92),
                [(gx - shift, GROUND_Y + 14), (gx + 10 - shift, GROUND_Y + 14), (gx + 16 - shift, GROUND_Y), (gx + 6 - shift, GROUND_Y)],
            )
        pg.draw.line(self._surface, (74, 128, 38), (0, GROUND_Y), (SCREEN_W, GROUND_Y), 2)
        pg.draw.line(self._surface, (186, 174, 114), (0, GROUND_Y + 14), (SCREEN_W, GROUND_Y + 14), 2)

        # Draw bird & optional golden flash on banana pickup
        self._draw_bird()
        if self._flash_timer > 0:
            pg.draw.rect(self._surface, (250, 204, 21), (0, 0, SCREEN_W, GROUND_Y), 4)

        return np.transpose(pg.surfarray.array3d(self._surface), axes=(1, 0, 2))

    def _check_collisions(self) -> tuple[bool, str, str, int]:
        """Returns (crashed, cause, pipe_type, bananas_picked_now)."""
        # Forgiving inner hitbox (matches classic Flappy Bird sprite transparency)
        bx1 = BIRD_X + 3
        by1 = self._bird_y + 2
        bx2 = BIRD_X + BIRD_W - 3
        by2 = self._bird_y + BIRD_H - 2
        bcx = (bx1 + bx2) * 0.5
        bcy = (by1 + by2) * 0.5

        if by2 >= GROUND_Y:
            return True, "ground", "none", 0

        bananas_now = 0
        for pipe in self._pipes:
            px1 = pipe.x + 2
            px2 = pipe.x + PIPE_W - 2
            # Check items first (slightly wider pickup radius for banana, fair radius for bomb)
            if pipe.is_dual:
                icx = pipe.x + PIPE_W * 0.5
                for item in pipe.items:
                    if item.collected:
                        continue
                    dist = math.hypot(bcx - icx, bcy - item.center_y)
                    if item.kind == "bomb" and dist < (item.radius + 9.0):
                        return True, "bomb", "dual", bananas_now
                    if item.kind == "banana" and dist < (item.radius + 14.0):
                        item.collected = True
                        bananas_now += 1

            # Check pipe rectangles
            if bx2 > px1 and bx1 < px2:
                if not pipe.is_dual:
                    if by1 < pipe.gap_top or by2 > pipe.gap_bottom:
                        return True, "pipe", "single", bananas_now
                else:
                    hit_top = by1 < pipe.u_top
                    hit_mid = by2 > pipe.u_bot and by1 < pipe.l_top
                    hit_bot = by2 > pipe.l_bot
                    if hit_top or hit_mid or hit_bot:
                        return True, "pipe", "dual", bananas_now

        return False, "none", "none", bananas_now

    def _get_obs(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)

    def _make_info(self) -> dict[str, Any]:
        return {
            "pipes": self._pipes_passed,
            "bananas": self._bananas_collected,
            "score": self._pipes_passed + self._bananas_collected,
            "dual_pipes_seen": self._dual_pipes_seen,
            "bombs_seen": self._bombs_seen,
            "bombs_avoided": self._bombs_avoided,
            "bananas_available": self._bananas_available,
            "speed_mode": self._speed_mode,
            "speed_mult": SPEED_TABLE[self._speed_mode],
            "episode_steps": self._ep_steps,
            "episode_reward": self._ep_reward,
            "death_cause": self._death_cause,
            "death_speed_mode": self._death_speed_mode,
            "death_pipe_type": self._death_pipe_type,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._bird_y = float(GROUND_Y * 0.45)
        self._bird_vel = 0.0
        self._bird_rot = 0.0
        self._ground_x = 0.0
        self._tick = 0
        self._speed_mode = "normal"
        self._speed_pipes_left = 0
        self._flash_timer = 0

        # Spawn initial 3 pipes with generous spacing
        p1 = self._spawn_pipe(SCREEN_W + 40.0)
        p2 = self._spawn_pipe(p1.x + (194.0 if p1.is_dual else 176.0))
        p3 = self._spawn_pipe(p2.x + (194.0 if p2.is_dual else 176.0))
        self._pipes = [p1, p2, p3]

        self._ep_steps = 0
        self._ep_reward = 0.0
        self._pipes_passed = 0
        self._bananas_collected = 0
        self._dual_pipes_seen = 0
        self._bombs_seen = 0
        self._bombs_avoided = 0
        self._bananas_available = 0
        self._death_cause = "none"
        self._death_speed_mode = "normal"
        self._death_pipe_type = "none"

        raw = self._render_rgb()
        self.last_raw_frame = raw
        self.last_substep_frames = (
            [{"rgb": raw, "pipes": 0, "bananas": 0, "speed_mode": "normal", "speed_mult": 1.0}]
            if self.capture_substeps
            else []
        )
        proc = preprocess_rgb_frame(raw, self.frame_size, GROUND_Y)
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(proc)
        return self._get_obs(), self._make_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        terminated = False
        truncated = False
        pipes_gained = 0
        bananas_gained = 0
        touched_top = False
        self.last_substep_frames = []

        for sub_i in range(self.frame_skip):
            sub_action = action if sub_i == 0 else 0
            self._tick += 1
            if self._flash_timer > 0:
                self._flash_timer -= 1

            # Bird physics
            if sub_action == 1:
                self._bird_vel = FLAP_VEL
            else:
                self._bird_vel = min(MAX_FALL_VEL, self._bird_vel + GRAVITY)
            self._bird_y += self._bird_vel
            if self._bird_y < 0:
                self._bird_y = 0.0
                touched_top = True

            # Move pipes & ground according to current speed multiplier
            vel_x = BASE_PIPE_VEL * SPEED_TABLE[self._speed_mode]
            self._ground_x += vel_x
            bird_mid = BIRD_X + BIRD_W * 0.5

            for pipe in self._pipes:
                pipe.x -= vel_x
                pipe_mid = pipe.x + PIPE_W * 0.5
                if not pipe.passed and pipe_mid <= bird_mid:
                    pipe.passed = True
                    self._pipes_passed += 1
                    pipes_gained += 1

                    # Track dual-channel stats
                    if pipe.is_dual:
                        self._dual_pipes_seen += 1
                        has_bomb = any(it.kind == "bomb" for it in pipe.items)
                        if has_bomb:
                            self._bombs_seen += 1
                            self._bombs_avoided += 1
                        # Count at most 1 reachable banana per pipe for fair collection rate
                        if any(it.kind == "banana" for it in pipe.items):
                            self._bananas_available += 1

                    # Apply pipe color speed effect
                    effect = PIPE_PALETTES[pipe.color]["effect"]
                    if effect in ("fast", "slow"):
                        self._speed_mode = effect
                        self._speed_pipes_left = 2
                    else:
                        if self._speed_pipes_left > 0:
                            self._speed_pipes_left -= 1
                            if self._speed_pipes_left == 0:
                                self._speed_mode = "normal"
                        else:
                            self._speed_mode = "normal"

            # Recycle off-screen pipes
            if self._pipes and self._pipes[0].x < -PIPE_W - 10:
                self._pipes.pop(0)
                last_p = self._pipes[-1]
                spacing = 194.0 if last_p.is_dual else 176.0
                self._pipes.append(self._spawn_pipe(last_p.x + spacing))

            # Collisions & pickups
            crashed, cause, pipe_type, b_now = self._check_collisions()
            if b_now > 0:
                self._bananas_collected += b_now
                bananas_gained += b_now
                self._flash_timer = 5

            if crashed:
                terminated = True
                self._death_cause = cause
                self._death_speed_mode = self._speed_mode
                self._death_pipe_type = pipe_type
                if cause == "bomb":
                    self._dual_pipes_seen += 1
                    self._bombs_seen += 1
            elif self.score_limit is not None and self._pipes_passed >= self.score_limit:
                truncated = True

            if self.capture_substeps:
                sub_rgb = self._render_rgb()
                self.last_raw_frame = sub_rgb
                self.last_substep_frames.append(
                    {
                        "rgb": sub_rgb,
                        "pipes": self._pipes_passed,
                        "bananas": self._bananas_collected,
                        "speed_mode": self._speed_mode,
                        "speed_mult": SPEED_TABLE[self._speed_mode],
                    }
                )

            if terminated or truncated:
                break

        if not self.capture_substeps:
            raw = self._render_rgb()
            self.last_raw_frame = raw
        else:
            raw = self.last_raw_frame

        proc = preprocess_rgb_frame(raw, self.frame_size, GROUND_Y)
        self._frames.append(proc)

        # Dense multi-objective reward
        if terminated:
            step_reward = self.bomb_penalty if self._death_cause == "bomb" else self.crash_penalty
        else:
            step_reward = (
                self.alive_reward
                + self.pipe_pass_reward * pipes_gained
                + self.banana_bonus_reward * bananas_gained
                - (0.5 if touched_top else 0.0)
            )

        self._ep_steps += 1
        self._ep_reward += step_reward

        return self._get_obs(), float(step_reward), terminated, truncated, self._make_info()

    def render(self) -> np.ndarray | None:
        return self.last_raw_frame

    def close(self) -> None:
        pass


def make_adv_env(
    seed: int = 42,
    frame_size: int = 84,
    frame_skip: int = 2,
    score_limit: int | None = 400,
    dual_prob: float = 0.10,
    bomb_prob: float = 0.65,
    color_probs: tuple[float, float, float] = (0.50, 0.25, 0.25),
    banana_bonus_reward: float = 1.5,
) -> Callable[[], AdvancedFlappyEnv]:
    def _thunk() -> AdvancedFlappyEnv:
        env = AdvancedFlappyEnv(
            frame_size=frame_size,
            frame_stack=4,
            frame_skip=frame_skip,
            score_limit=score_limit,
            dual_prob=dual_prob,
            bomb_prob=bomb_prob,
            color_probs=color_probs,
            banana_bonus_reward=banana_bonus_reward,
        )
        env.reset(seed=seed)
        return env

    return _thunk


def make_adv_vec_env(
    num_envs: int,
    seed: int = 42,
    frame_size: int = 84,
    frame_skip: int = 2,
    score_limit: int | None = 400,
    dual_prob: float = 0.10,
    bomb_prob: float = 0.65,
    color_probs: tuple[float, float, float] = (0.50, 0.25, 0.25),
    banana_bonus_reward: float = 1.5,
    async_vec: bool = True,
) -> gym.vector.VectorEnv:
    fns = [
        make_adv_env(
            seed=seed + i * 101,
            frame_size=frame_size,
            frame_skip=frame_skip,
            score_limit=score_limit,
            dual_prob=dual_prob,
            bomb_prob=bomb_prob,
            color_probs=color_probs,
            banana_bonus_reward=banana_bonus_reward,
        )
        for i in range(num_envs)
    ]
    if async_vec and num_envs > 1:
        return gym.vector.AsyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def extract_adv_done_episodes(
    terminated: np.ndarray,
    truncated: np.ndarray,
    infos: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract finished episode stats & death diagnostics from VectorEnv infos."""
    done_mask = np.logical_or(terminated, truncated)
    if not np.any(done_mask):
        return []
    episodes: list[dict[str, Any]] = []
    fi = infos.get("final_info")
    has_fi = infos.get("_final_info")
    for idx in np.where(done_mask)[0]:
        use_fi = isinstance(fi, dict) and has_fi is not None and has_fi[idx]
        src = fi if use_fi else infos
        episodes.append(
            {
                "env_idx": int(idx),
                "pipes": int(src["pipes"][idx]),
                "bananas": int(src["bananas"][idx]),
                "score": int(src["score"][idx]),
                "dual_pipes_seen": int(src["dual_pipes_seen"][idx]),
                "bombs_seen": int(src["bombs_seen"][idx]),
                "bombs_avoided": int(src["bombs_avoided"][idx]),
                "bananas_available": int(src["bananas_available"][idx]),
                "episode_steps": int(src["episode_steps"][idx]),
                "episode_reward": float(src["episode_reward"][idx]),
                "death_cause": str(src["death_cause"][idx]),
                "death_speed_mode": str(src["death_speed_mode"][idx]),
                "death_pipe_type": str(src["death_pipe_type"][idx]),
                "terminated": bool(terminated[idx]),
                "truncated": bool(truncated[idx]),
            }
        )
    return episodes
