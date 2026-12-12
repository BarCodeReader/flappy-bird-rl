"""Evaluation runner, H.264 MP4 gameplay recorder, and CNN vision diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common.env import FlappyVisionEnv
from common.utils import VIDEOS_DIR, ensure_dir


PolicyFn = Callable[[np.ndarray], int]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _compose_hud_frame(
    raw_rgb: np.ndarray,
    algo_label: str,
    score: int,
    target_pipes: int,
    step: int,
    speedup: float,
    banner_text: str | None = None,
) -> np.ndarray:
    """Attach a crisp 48px top HUD bar (total 288x560, H.264 macroblock-aligned)."""
    h, w, _ = raw_rgb.shape
    hud_h = 48
    canvas = Image.new("RGB", (w, h + hud_h), (15, 23, 42))
    canvas.paste(Image.fromarray(raw_rgb), (0, hud_h))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(13)
    font_meta = _load_font(11)
    font_big = _load_font(16)

    # Top bar background & divider
    draw.rectangle([(0, 0), (w, hud_h)], fill=(15, 23, 42))
    draw.line([(0, hud_h - 1), (w, hud_h - 1)], fill=(51, 65, 85), width=1)

    # Left: algorithm name + speedup
    draw.text((8, 6), algo_label, fill=(248, 250, 252), font=font_title)
    speed_str = f"{speedup:.0f}x" if abs(speedup - round(speedup)) < 0.05 else f"{speedup:.1f}x"
    draw.text((8, 25), f"Step {step}  |  {speed_str} Speed", fill=(148, 163, 184), font=font_meta)

    # Right: live pipe score
    score_color = (52, 211, 153) if score >= target_pipes else (251, 191, 36)
    score_str = f"{score}/{target_pipes}"
    draw.text((w - 88, 6), "PIPES", fill=(148, 163, 184), font=font_meta)
    draw.text((w - 88, 20), score_str, fill=score_color, font=font_big)

    # Progress bar along bottom of HUD
    progress = min(1.0, score / max(1, target_pipes))
    bar_y = hud_h - 4
    draw.rectangle([(0, bar_y), (w, hud_h - 1)], fill=(30, 41, 59))
    if progress > 0:
        fill_color = (16, 185, 129) if score >= target_pipes else (56, 189, 248)
        draw.rectangle([(0, bar_y), (int(w * progress), hud_h - 1)], fill=fill_color)

    # Optional completion banner overlay
    if banner_text:
        box_y1 = hud_h + h // 2 - 36
        box_y2 = hud_h + h // 2 + 36
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.rounded_rectangle(
            [(18, box_y1), (w - 18, box_y2)],
            radius=10,
            fill=(15, 23, 42, 225),
            outline=(52, 211, 153, 255) if score >= target_pipes else (248, 113, 113, 255),
            width=2,
        )
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        title_color = (52, 211, 153) if score >= target_pipes else (248, 113, 113)
        draw.text((32, box_y1 + 14), banner_text, fill=title_color, font=font_big)
        draw.text(
            (32, box_y1 + 40),
            f"{algo_label}  |  Final Pipes: {score}",
            fill=(226, 232, 240),
            font=font_meta,
        )

    return np.asarray(canvas, dtype=np.uint8)


def evaluate_policy(
    policy_fn: PolicyFn,
    num_episodes: int = 10,
    score_limit: int = 250,
    base_seed: int = 1000,
    frame_skip: int = 2,
) -> dict[str, Any]:
    """Run deterministic evaluation episodes and report real pipes-passed stats."""
    env = FlappyVisionEnv(
        frame_skip=frame_skip,
        score_limit=score_limit,
        capture_substeps=False,
    )
    scores: list[int] = []
    lengths: list[int] = []
    rewards: list[float] = []

    try:
        for i in range(num_episodes):
            obs, _ = env.reset(seed=base_seed + i * 37)
            done = False
            while not done:
                action = policy_fn(obs)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
            scores.append(int(info["score"]))
            lengths.append(int(info["episode_steps"]))
            rewards.append(float(info["episode_reward"]))
    finally:
        env.close()

    return {
        "num_episodes": num_episodes,
        "score_limit": score_limit,
        "mean_score": round(float(np.mean(scores)), 2),
        "std_score": round(float(np.std(scores)), 2),
        "max_score": int(max(scores)),
        "min_score": int(min(scores)),
        "median_score": round(float(np.median(scores)), 2),
        "mean_steps": round(float(np.mean(lengths)), 1),
        "mean_reward": round(float(np.mean(rewards)), 2),
        "scores": scores,
        "target_200_achieved": bool(max(scores) >= 200),
        "target_200_rate": round(sum(1 for s in scores if s >= 200) / max(1, num_episodes), 3),
    }


def record_gameplay_mp4(
    policy_fn: PolicyFn,
    algo_slug: str,
    algo_label: str,
    target_pipes: int = 200,
    max_attempts: int = 8,
    base_seed: int = 2026,
    frame_skip: int = 2,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Record a fixed target_pipes (200) gameplay MP4 with adaptive speedup.

    Tries up to `max_attempts` seeds, stopping immediately once a full 200-pipe run
    is captured (or keeping the highest-scoring episode if < 200 pipes).
    """
    ensure_dir(VIDEOS_DIR)
    mp4_path = output_path or (VIDEOS_DIR / f"{algo_slug}.mp4")

    best_frames: list[tuple[np.ndarray, int, int]] = []
    best_score = -1
    best_seed = base_seed
    reached_target = False

    env = FlappyVisionEnv(
        frame_skip=frame_skip,
        score_limit=target_pipes,
        capture_substeps=True,
    )
    try:
        for attempt in range(max_attempts):
            seed = base_seed + attempt * 97
            obs, _ = env.reset(seed=seed)
            run_frames: list[tuple[np.ndarray, int, int]] = []
            if env.last_raw_frame is not None:
                run_frames.append((env.last_raw_frame.copy(), 0, 0))
            done = False
            step_idx = 0
            while not done:
                action = policy_fn(obs)
                obs, _, term, trunc, info = env.step(action)
                step_idx += 1
                for sub_rgb, sub_score in env.last_substep_frames:
                    run_frames.append((sub_rgb.copy(), int(sub_score), step_idx))
                done = term or trunc

            final_score = int(info["score"])
            if final_score > best_score:
                best_score = final_score
                best_frames = run_frames
                best_seed = seed
            if final_score >= target_pipes:
                reached_target = True
                break
    finally:
        env.close()

    # Adaptive speedup: 4x (stride=2, 60fps) for long 200-pipe runs (~60s smooth MP4),
    # 2x for medium runs, 1x for very short episodes so crashes remain clearly visible.
    n_native = len(best_frames)
    if n_native >= 2400:
        stride, out_fps, speedup = 2, 60, 4.0
    elif n_native >= 900:
        stride, out_fps, speedup = 1, 60, 2.0
    else:
        stride, out_fps, speedup = 1, 30, 1.0

    sampled = best_frames[::stride]
    if sampled and sampled[-1] is not best_frames[-1]:
        sampled.append(best_frames[-1])

    writer = imageio.get_writer(
        str(mp4_path),
        fps=out_fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
        quality=8,
        output_params=["-movflags", "+faststart"],
    )
    written = 0
    try:
        for raw_rgb, sc, st in sampled:
            composed = _compose_hud_frame(
                raw_rgb=raw_rgb,
                algo_label=algo_label,
                score=sc,
                target_pipes=target_pipes,
                step=st,
                speedup=speedup,
            )
            writer.append_data(composed)
            written += 1

        # Hold celebratory / end card for 1.5 seconds
        if sampled:
            last_rgb, last_sc, last_st = sampled[-1]
            banner = (
                f"TARGET {target_pipes} PIPES CLEARED!"
                if last_sc >= target_pipes
                else f"EPISODE ENDED ({last_sc} PIPES)"
            )
            end_frame = _compose_hud_frame(
                raw_rgb=last_rgb,
                algo_label=algo_label,
                score=last_sc,
                target_pipes=target_pipes,
                step=last_st,
                speedup=speedup,
                banner_text=banner,
            )
            for _ in range(int(out_fps * 1.5)):
                writer.append_data(end_frame)
                written += 1
    finally:
        writer.close()

    size_mb = round(mp4_path.stat().st_size / (1024 * 1024), 2)
    return {
        "path": str(mp4_path),
        "filename": mp4_path.name,
        "pipes_recorded": int(best_score),
        "target_pipes": int(target_pipes),
        "reached_target": bool(reached_target),
        "seed": int(best_seed),
        "native_frames": n_native,
        "encoded_frames": written,
        "fps": out_fps,
        "speedup": speedup,
        "duration_sec": round(written / out_fps, 1),
        "size_mb": size_mb,
    }


def export_vision_pipeline_samples(output_dir: Path) -> dict[str, str]:
    """Save raw RGB frame and 4-frame 84x84 stacked CNN input visualization."""
    ensure_dir(output_dir)
    env = FlappyVisionEnv(frame_skip=2, score_limit=50, capture_substeps=False)
    try:
        obs, _ = env.reset(seed=7)
        # Advance several steps so pipes and bird movement are clearly visible
        for i in range(18):
            action = 1 if i in (3, 10, 16) else 0
            obs, _, term, trunc, _ = env.step(action)
            if term or trunc:
                obs, _ = env.reset(seed=7 + i)
        raw_rgb = env.last_raw_frame
        assert raw_rgb is not None

        raw_path = output_dir / "vision_raw.png"
        Image.fromarray(raw_rgb).save(raw_path)

        # Build 4-frame strip (4 x 84x84 upscaled cleanly with nearest-neighbor)
        scale = 2
        pad = 10
        tile = 84 * scale
        strip_w = 4 * tile + 5 * pad
        strip_h = tile + 42
        canvas = Image.new("RGB", (strip_w, strip_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(12)

        labels = ["t-3", "t-2", "t-1", "t (now)"]
        for idx in range(4):
            frame_rgb = np.transpose(obs[idx * 3 : (idx + 1) * 3], (1, 2, 0))
            tile_img = Image.fromarray(frame_rgb).resize(
                (tile, tile), Image.Resampling.NEAREST
            )
            x0 = pad + idx * (tile + pad)
            y0 = 30
            canvas.paste(tile_img, (x0, y0))
            draw.rectangle([(x0 - 1, y0 - 1), (x0 + tile, y0 + tile)], outline=(56, 189, 248), width=1)
            draw.text((x0 + 6, 8), f"RGB {labels[idx]} · 84x84", fill=(226, 232, 240), font=font)

        stack_path = output_dir / "vision_stack.png"
        canvas.save(stack_path)
    finally:
        env.close()

    return {
        "raw_frame": raw_path.name,
        "stack_frames": stack_path.name,
    }
