"""Evaluation, death-cause diagnostics, MP4 recording (+faststart), and visual samples for Part 2."""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from advanced.env import AdvancedFlappyEnv
from common.utils import VIDEOS_DIR, ensure_dir

PolicyFn = Callable[[np.ndarray], int]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _compose_adv_hud(
    raw_rgb: np.ndarray,
    label: str,
    pipes: int,
    bananas: int,
    target_pipes: int,
    speed_mode: str,
    speed_mult: float,
    speedup: float,
    banner_text: str | None = None,
) -> np.ndarray:
    """Attach a 64px top HUD bar (total 288x576, H.264 macroblock-aligned)."""
    h, w, _ = raw_rgb.shape
    hud_h = 64
    canvas = Image.new("RGB", (w, h + hud_h), (15, 23, 42))
    canvas.paste(Image.fromarray(raw_rgb), (0, hud_h))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(12)
    f_meta = _load_font(10)
    f_big = _load_font(15)

    draw.rectangle([(0, 0), (w, hud_h)], fill=(15, 23, 42))
    draw.line([(0, hud_h - 1), (w, hud_h - 1)], fill=(51, 65, 85), width=1)

    # Left: Version label + Speed Mode badge
    draw.text((8, 6), label, fill=(248, 250, 252), font=f_title)
    spd_colors = {
        "fast": ((239, 68, 68), "TURBO 1.4x"),
        "slow": ((59, 130, 246), "SLOW 0.7x"),
        "normal": ((34, 197, 94), "NORM 1.0x"),
    }
    scol, stxt = spd_colors.get(speed_mode, ((34, 197, 94), f"{speed_mult:.1f}x"))
    draw.rounded_rectangle([(8, 25), (96, 42)], radius=4, fill=scol)
    draw.text((14, 28), stxt, fill=(255, 255, 255), font=f_meta)
    spd_str = f"{speedup:.0f}x Video" if abs(speedup - round(speedup)) < 0.05 else f"{speedup:.1f}x Video"
    draw.text((102, 28), spd_str, fill=(148, 163, 184), font=f_meta)

    # Right: Pipes & Bananas
    p_col = (52, 211, 153) if pipes >= target_pipes else (56, 189, 248)
    draw.text((w - 118, 6), f"PIPES {pipes}/{target_pipes}", fill=p_col, font=f_title)
    draw.text((w - 118, 24), f"BANANA +{bananas}", fill=(250, 204, 21), font=f_title)
    draw.text((w - 118, 42), f"TOTAL {pipes + bananas}", fill=(226, 232, 240), font=f_meta)

    # Progress bar
    progress = min(1.0, pipes / max(1, target_pipes))
    draw.rectangle([(0, hud_h - 4), (w, hud_h - 1)], fill=(30, 41, 59))
    if progress > 0:
        draw.rectangle([(0, hud_h - 4), (int(w * progress), hud_h - 1)], fill=p_col)

    if banner_text:
        y1 = hud_h + h // 2 - 42
        y2 = hud_h + h // 2 + 42
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        ok = pipes >= target_pipes
        od.rounded_rectangle(
            [(14, y1), (w - 14, y2)],
            radius=10,
            fill=(15, 23, 42, 230),
            outline=(52, 211, 153, 255) if ok else (248, 113, 113, 255),
            width=2,
        )
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.text((26, y1 + 14), banner_text, fill=(52, 211, 153) if ok else (248, 113, 113), font=f_big)
        draw.text(
            (26, y1 + 42),
            f"Pipes: {pipes}  |  Bananas: +{bananas}  |  Total: {pipes + bananas}",
            fill=(226, 232, 240),
            font=f_meta,
        )

    return np.asarray(canvas, dtype=np.uint8)


def evaluate_advanced_policy(
    policy_fn: PolicyFn,
    num_episodes: int = 12,
    score_limit: int = 250,
    frame_size: int = 84,
    frame_skip: int = 2,
    dual_prob: float = 0.10,
    base_seed: int = 5000,
) -> dict[str, Any]:
    """Evaluate deterministically on the exact target distribution (10% dual-channel) with failure breakdown."""
    env = AdvancedFlappyEnv(
        frame_size=frame_size,
        frame_skip=frame_skip,
        score_limit=score_limit,
        dual_prob=dual_prob,
        capture_substeps=False,
    )
    pipes_list: list[int] = []
    bananas_list: list[int] = []
    total_list: list[int] = []
    steps_list: list[int] = []
    death_causes: Counter[str] = Counter()
    death_speeds: Counter[str] = Counter()
    death_pipe_types: Counter[str] = Counter()
    bombs_seen = 0
    bombs_avoided = 0
    bananas_avail = 0
    bananas_got = 0

    try:
        for i in range(num_episodes):
            obs, _ = env.reset(seed=base_seed + i * 41)
            done = False
            while not done:
                action = policy_fn(obs)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc

            pipes_list.append(int(info["pipes"]))
            bananas_list.append(int(info["bananas"]))
            total_list.append(int(info["score"]))
            steps_list.append(int(info["episode_steps"]))
            bombs_seen += int(info["bombs_seen"])
            bombs_avoided += int(info["bombs_avoided"])
            bananas_avail += int(info["bananas_available"])
            bananas_got += int(info["bananas"])

            if info["death_cause"] != "none":
                death_causes[info["death_cause"]] += 1
                death_speeds[info["death_speed_mode"]] += 1
                death_pipe_types[info["death_pipe_type"]] += 1
            else:
                death_causes["cleared_limit"] += 1
    finally:
        env.close()

    return {
        "num_episodes": num_episodes,
        "score_limit": score_limit,
        "mean_pipes": round(float(np.mean(pipes_list)), 2),
        "std_pipes": round(float(np.std(pipes_list)), 2),
        "max_pipes": int(max(pipes_list)),
        "min_pipes": int(min(pipes_list)),
        "median_pipes": round(float(np.median(pipes_list)), 2),
        "mean_bananas": round(float(np.mean(bananas_list)), 2),
        "mean_total_score": round(float(np.mean(total_list)), 2),
        "max_total_score": int(max(total_list)),
        "mean_steps": round(float(np.mean(steps_list)), 1),
        "pipes_per_ep": pipes_list,
        "bananas_per_ep": bananas_list,
        "target_200_achieved": bool(max(pipes_list) >= 200),
        "target_200_rate": round(sum(1 for p in pipes_list if p >= 200) / max(1, num_episodes), 3),
        "bombs_seen": bombs_seen,
        "bombs_avoided": bombs_avoided,
        "bomb_avoid_rate": round(bombs_avoided / max(1, bombs_seen), 3),
        "bananas_available": bananas_avail,
        "bananas_collected_total": bananas_got,
        "banana_collect_rate": round(min(1.0, bananas_got / max(1, bananas_avail)), 3),
        "death_causes": dict(death_causes),
        "death_speeds": dict(death_speeds),
        "death_pipe_types": dict(death_pipe_types),
    }


def record_advanced_mp4(
    policy_fn: PolicyFn,
    slug: str,
    label: str,
    frame_size: int = 84,
    frame_skip: int = 2,
    dual_prob: float = 0.10,
    target_pipes: int = 200,
    max_attempts: int = 12,
    base_seed: int = 5000,
) -> dict[str, Any]:
    """Record fixed 200-pipe accelerated +faststart H.264 MP4 on Advanced Flappy Bird."""
    out_dir = ensure_dir(VIDEOS_DIR / "advanced")
    mp4_path = out_dir / f"{slug}.mp4"

    best_frames: list[dict[str, Any]] = []
    best_pipes = -1
    best_bananas = 0
    best_seed = base_seed
    reached = False

    env = AdvancedFlappyEnv(
        frame_size=frame_size,
        frame_skip=frame_skip,
        score_limit=target_pipes,
        dual_prob=dual_prob,
        capture_substeps=True,
    )
    try:
        for attempt in range(max_attempts):
            seed = base_seed + attempt * 41
            obs, _ = env.reset(seed=seed)
            run_frames = list(env.last_substep_frames)
            done = False
            while not done:
                action = policy_fn(obs)
                obs, _, term, trunc, info = env.step(action)
                run_frames.extend(env.last_substep_frames)
                done = term or trunc

            pipes = int(info["pipes"])
            if pipes > best_pipes or (pipes == best_pipes and int(info["bananas"]) > best_bananas):
                best_pipes = pipes
                best_bananas = int(info["bananas"])
                best_frames = run_frames
                best_seed = seed
            if pipes >= target_pipes:
                reached = True
                break
    finally:
        env.close()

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
        for fr in sampled:
            composed = _compose_adv_hud(
                raw_rgb=fr["rgb"],
                label=label,
                pipes=fr["pipes"],
                bananas=fr["bananas"],
                target_pipes=target_pipes,
                speed_mode=fr["speed_mode"],
                speed_mult=fr["speed_mult"],
                speedup=speedup,
            )
            writer.append_data(composed)
            written += 1

        if sampled:
            last = sampled[-1]
            banner = (
                f"200 PIPES CLEARED!"
                if last["pipes"] >= target_pipes
                else f"RUN ENDED ({last['pipes']} PIPES)"
            )
            end_frame = _compose_adv_hud(
                raw_rgb=last["rgb"],
                label=label,
                pipes=last["pipes"],
                bananas=last["bananas"],
                target_pipes=target_pipes,
                speed_mode=last["speed_mode"],
                speed_mult=last["speed_mult"],
                speedup=speedup,
                banner_text=banner,
            )
            for _ in range(int(out_fps * 1.5)):
                writer.append_data(end_frame)
                written += 1
    finally:
        writer.close()

    # Extract crisp JPEG poster
    poster_path = out_dir / f"poster_{slug}.jpg"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for ts in ("00:00:02", "00:00:00.2"):
        res = subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(mp4_path), "-frames:v", "1", "-q:v", "4", str(poster_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and poster_path.exists() and poster_path.stat().st_size > 1000:
            break

    return {
        "path": str(mp4_path),
        "filename": mp4_path.name,
        "poster_filename": poster_path.name if poster_path.exists() else None,
        "pipes_recorded": best_pipes,
        "bananas_recorded": best_bananas,
        "total_recorded": best_pipes + best_bananas,
        "target_pipes": target_pipes,
        "reached_target": reached,
        "seed": best_seed,
        "native_frames": n_native,
        "encoded_frames": written,
        "fps": out_fps,
        "speedup": speedup,
        "duration_sec": round(written / out_fps, 1),
        "size_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2),
    }


def export_advanced_showcase_frames(output_dir: Path) -> dict[str, str]:
    """Export crisp visual illustrations of Red/Blue/Green pipes, Dual-Channel Bomb & Banana, and 96x96 stack."""
    ensure_dir(output_dir)
    env = AdvancedFlappyEnv(frame_size=96, dual_prob=1.0, bomb_prob=0.75, capture_substeps=False)
    saved: dict[str, str] = {}
    try:
        # Grab a vivid dual-channel frame with Bomb + Banana visible
        obs, _ = env.reset(seed=2026)
        for i in range(28):
            act = 1 if i in (4, 12, 20, 26) else 0
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                obs, _ = env.reset(seed=2026 + i)
        assert env.last_raw_frame is not None
        p_dual = output_dir / "adv_dual_scene.png"
        Image.fromarray(env.last_raw_frame).save(p_dual)
        saved["dual_scene"] = p_dual.name

        # Build 4-frame 96x96 RGB stack strip
        tile = 160
        pad = 10
        canvas = Image.new("RGB", (4 * tile + 5 * pad, tile + 40), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        font = _load_font(12)
        labels = ["t-3", "t-2", "t-1", "t (now)"]
        for idx in range(4):
            fr = np.transpose(obs[idx * 3 : (idx + 1) * 3], (1, 2, 0))
            timg = Image.fromarray(fr).resize((tile, tile), Image.Resampling.NEAREST)
            x0 = pad + idx * (tile + pad)
            canvas.paste(timg, (x0, 28))
            draw.rectangle([(x0 - 1, 27), (x0 + tile, 28 + tile)], outline=(56, 189, 248), width=1)
            draw.text((x0 + 6, 7), f"RGB {labels[idx]} · 96x96", fill=(226, 232, 240), font=font)
        p_stack = output_dir / "adv_vision_stack.png"
        canvas.save(p_stack)
        saved["vision_stack"] = p_stack.name

        # Export 3-panel mechanics strip: Red Turbo (1.4x) | Blue Slow-Mo (0.7x) | Dual-Channel Bomb+Banana
        panels: list[tuple[str, np.ndarray]] = []
        for title, mode, pipe_color, is_dual in [
            ("Red Pipe · Turbo 1.4x", "fast", "red", False),
            ("Blue Pipe · Slow 0.7x", "slow", "blue", False),
            ("Dual-Channel · Bomb & Banana", "normal", "green", True),
        ]:
            env._rng = np.random.default_rng(77)
            env.reset(seed=77)
            env._speed_mode = mode
            env._bird_y = 175.0
            env.dual_prob = 1.0 if is_dual else 0.0
            p = env._spawn_pipe(150.0)
            p.color = pipe_color
            if is_dual and not any(it.kind == "bomb" for it in p.items):
                from advanced.env import ChannelItem
                p.items = [
                    ChannelItem("bomb", 0, (p.u_top + p.u_bot) * 0.5, 14.0),
                    ChannelItem("banana", 1, (p.l_top + p.l_bot) * 0.5, 14.0),
                ]
            env._pipes = [p]
            panels.append((title, env._render_rgb()))

        pw, ph = 220, 390
        mpad = 14
        strip = Image.new("RGB", (3 * pw + 4 * mpad, ph + 44), (15, 23, 42))
        sdraw = ImageDraw.Draw(strip)
        for i, (ptitle, prgb) in enumerate(panels):
            im = Image.fromarray(prgb).resize((pw, ph), Image.Resampling.BILINEAR)
            x0 = mpad + i * (pw + mpad)
            strip.paste(im, (x0, 34))
            sdraw.rectangle([(x0 - 1, 33), (x0 + pw, 34 + ph)], outline=(51, 65, 85), width=1)
            sdraw.text((x0 + 8, 10), ptitle, fill=(241, 245, 249), font=font)
        p_mech = output_dir / "adv_mechanics_strip.png"
        strip.save(p_mech)
        saved["mechanics_strip"] = p_mech.name
    finally:
        env.close()

    return saved
