"""Aggregate training logs, evaluation summaries, and MP4 videos into web/data/report_data.js."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from common.recorder import evaluate_policy, export_vision_pipeline_samples, record_gameplay_mp4
from common.utils import RESULTS_DIR, VIDEOS_DIR, WEB_DIR, ensure_dir, get_hardware_info

ALGO_ORDER = ["ppo", "d3qn", "dqn", "a2c", "reinforce"]

ALGO_COLORS = {
    "ppo": "#38bdf8",        # sky blue
    "d3qn": "#f59e0b",       # amber
    "dqn": "#fb7185",        # rose
    "a2c": "#a78bfa",        # violet
    "reinforce": "#34d399",  # emerald
    "random": "#94a3b8",     # slate
}

ALGO_TAXONOMY = {
    "dqn": {
        "family": "Value-Based · Off-Policy",
        "update_rule": "Q(s,a) ← r + γ max_a' Q_target(s', a')",
        "sample_reuse": "High (100k uint8 Replay Buffer)",
        "exploration": "Flappy-aware ε-greedy (p_flap=0.12)",
        "head_summary": "512-D → Q(s, a) [2]",
        "strengths": "High sample efficiency; simple classic deep RL baseline.",
        "limitations": "Max-operator can overestimate Q-values; sensitive to target sync cadence.",
    },
    "d3qn": {
        "family": "Value-Based · Off-Policy",
        "update_rule": "Q(s,a) ← r + γ Q_target(s', argmax Q_online(s', a')) with V+A Dueling",
        "sample_reuse": "High (100k uint8 Replay Buffer + Polyak τ=0.005)",
        "exploration": "Flappy-aware ε-greedy (p_flap=0.12)",
        "head_summary": "512-D → V(s) [256→1] + A(s,a) [256→2]",
        "strengths": "Eliminates Q overestimation; decouples state safety from flap advantage.",
        "limitations": "Larger network & Replay Buffer memory footprint than vanilla DQN.",
    },
    "reinforce": {
        "family": "Policy Gradient (MC) · On-Policy",
        "update_rule": "∇J = E[∇ log π(a|s) · (G_t − b)] (Full-Episode Monte Carlo)",
        "sample_reuse": "None (Strictly fresh episodes per update)",
        "exploration": "Stochastic Categorical policy + entropy bonus",
        "head_summary": "512-D → Policy Logits [2] (No Critic)",
        "strengths": "Unbiased Monte Carlo return; conceptually purest policy gradient.",
        "limitations": "High gradient variance & slow credit assignment on long visual episodes.",
    },
    "a2c": {
        "family": "Actor-Critic (TD/GAE) · On-Policy",
        "update_rule": "∇J = E[∇ log π(a|s) · A_GAE] + c_v L_value − c_e H(π)",
        "sample_reuse": "Single-pass (16-step rollout × 10 parallel envs)",
        "exploration": "Stochastic Categorical policy + decaying entropy",
        "head_summary": "512-D → Actor [2] + Critic [1]",
        "strengths": "Drastically lower variance than REINFORCE via Critic + GAE; fast synchronous updates.",
        "limitations": "Unconstrained policy steps can occasionally overshoot without trust-region clipping.",
    },
    "ppo": {
        "family": "Actor-Critic (Clipped) · On-Policy",
        "update_rule": "L_CLIP = E[min(r_t A_t, clip(r_t, 1±ε) A_t)] over 4 epochs",
        "sample_reuse": "Moderate (4 epochs × 5 minibatches per rollout)",
        "exploration": "Stochastic Categorical policy + decaying entropy",
        "head_summary": "512-D → Actor [2] + Critic [1]",
        "strengths": "Clipped surrogate prevents destructive updates; highly stable convergence to 200+ pipes.",
        "limitations": "Needs more environment interactions than off-policy replay methods.",
    },
}


def _read_jsonl(path: Path, max_points: int = 350) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    if len(rows) > max_points:
        stride = max(1, len(rows) // max_points)
        sampled = rows[::stride]
        if sampled[-1] is not rows[-1]:
            sampled.append(rows[-1])
        return sampled
    return rows


def _ensure_random_baseline() -> dict[str, Any]:
    """Ensure untrained random policy evaluation & MP4 exist for comparison."""
    import numpy as np

    summary_path = RESULTS_DIR / "random_baseline" / "summary.json"
    mp4_path = VIDEOS_DIR / "random_baseline.mp4"
    if summary_path.exists() and mp4_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(42)
    policy_fn = lambda obs: int(rng.random() < 0.12)
    ev = evaluate_policy(policy_fn, num_episodes=10, score_limit=250, base_seed=3000)
    vinfo = record_gameplay_mp4(
        policy_fn,
        algo_slug="random_baseline",
        algo_label="Random Baseline",
        target_pipes=200,
        max_attempts=3,
        base_seed=4000,
    )
    data = {
        "algo": "random_baseline",
        "display_name": "Random Baseline",
        "category": "Baseline",
        "description": "Untrained stochastic baseline (p_flap=0.12) demonstrating pre-training difficulty.",
        "status": "completed",
        "final_eval": ev,
        "video": vinfo,
    }
    ensure_dir(summary_path.parent)
    summary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def _extract_poster(mp4_path: Path, poster_path: Path) -> str | None:
    """Extract a crisp lightweight JPEG poster frame so <video preload='none'> renders instantly."""
    if not mp4_path.exists():
        return None
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # Grab a frame ~2s in (or first frame for very short videos) so bird + pipes + HUD are visible
    for ts in ("00:00:02", "00:00:00.2"):
        res = subprocess.run(
            [ffmpeg, "-y", "-ss", ts, "-i", str(mp4_path), "-frames:v", "1", "-q:v", "4", str(poster_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and poster_path.exists() and poster_path.stat().st_size > 1000:
            return f"assets/{poster_path.name}"
    return None


def build_report() -> Path:
    web_data_dir = ensure_dir(WEB_DIR / "data")
    web_videos_dir = ensure_dir(WEB_DIR / "videos")
    web_assets_dir = ensure_dir(WEB_DIR / "assets")

    # Export / refresh vision pipeline illustrations
    vision_files = export_vision_pipeline_samples(web_assets_dir)

    # Copy random baseline video + poster
    random_data = _ensure_random_baseline()
    rand_mp4 = VIDEOS_DIR / "random_baseline.mp4"
    if rand_mp4.exists():
        dst_rand = web_videos_dir / rand_mp4.name
        shutil.copy2(rand_mp4, dst_rand)
        random_data["web_video"] = f"videos/{rand_mp4.name}"
        random_data["web_poster"] = _extract_poster(dst_rand, web_assets_dir / "poster_random_baseline.jpg")

    algorithms: list[dict[str, Any]] = []
    hardware_info = get_hardware_info()

    for algo in ALGO_ORDER:
        algo_dir = RESULTS_DIR / algo
        summary_path = algo_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("hardware"):
            hardware_info = summary["hardware"]

        train_log = _read_jsonl(algo_dir / "train_log.jsonl", max_points=260)
        eval_log = _read_jsonl(algo_dir / "eval_log.jsonl", max_points=160)

        # Copy MP4 into web/videos/ + extract poster thumbnail
        web_video = None
        web_poster = None
        src_video = VIDEOS_DIR / f"{algo}.mp4"
        if src_video.exists():
            dst_video = web_videos_dir / src_video.name
            shutil.copy2(src_video, dst_video)
            web_video = f"videos/{src_video.name}"
            web_poster = _extract_poster(dst_video, web_assets_dir / f"poster_{algo}.jpg")

        algorithms.append(
            {
                **summary,
                "color": ALGO_COLORS.get(algo, "#38bdf8"),
                "taxonomy": ALGO_TAXONOMY.get(algo, {}),
                "train_log": train_log,
                "eval_log": eval_log,
                "web_video": web_video,
                "web_poster": web_poster,
            }
        )

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_pipes": 200,
        "hardware": hardware_info,
        "vision_assets": {
            "raw_frame": f"assets/{vision_files['raw_frame']}",
            "stack_frames": f"assets/{vision_files['stack_frames']}",
        },
        "random_baseline": random_data,
        "algorithms": algorithms,
    }

    # Minify JS bundle so page boot is instant (<100 KB), keep pretty JSON for inspection
    json_path = web_data_dir / "report_data.json"
    js_path = web_data_dir / "report_data.js"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    compact_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    js_path.write_text(f"window.FLAPPY_BENCHMARK_DATA={compact_js};\n", encoding="utf-8")

    print(f"[build_report] Wrote {js_path} ({len(algorithms)} algorithms).")
    return WEB_DIR / "index.html"


if __name__ == "__main__":
    out = build_report()
    print(f"[build_report] Open webpage at: {out}")
