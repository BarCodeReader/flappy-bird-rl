"""Aggregate Part 2 advanced iteration logs, death diagnostics, and MP4s into web/data/advanced_data.js."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from advanced.recorder import export_advanced_showcase_frames
from common.utils import RESULTS_DIR, VIDEOS_DIR, WEB_DIR, ensure_dir, get_hardware_info

VERSION_ORDER = ["v0_baseline", "v1_vision", "v2_curriculum", "v3_ppo", "v3_dqn"]

VERSION_COLORS = {
    "v0_baseline": "#94a3b8",    # slate
    "v1_vision": "#a78bfa",      # violet
    "v2_curriculum": "#38bdf8",  # sky
    "v3_ppo": "#34d399",         # emerald
    "v3_dqn": "#f59e0b",         # amber
}


def _read_jsonl(path: Path, max_points: int = 240) -> list[dict[str, Any]]:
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


def build_advanced_report() -> Path:
    web_data_dir = ensure_dir(WEB_DIR / "data")
    web_vid_dir = ensure_dir(WEB_DIR / "videos" / "advanced")
    web_asset_dir = ensure_dir(WEB_DIR / "assets" / "advanced")

    showcase_assets = export_advanced_showcase_frames(web_asset_dir)

    iterations: list[dict[str, Any]] = []
    hardware = get_hardware_info()

    for vid in VERSION_ORDER:
        run_dir = RESULTS_DIR / "advanced" / vid
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("hardware"):
            hardware = summary["hardware"]

        train_log = _read_jsonl(run_dir / "train_log.jsonl", max_points=240)
        eval_log = _read_jsonl(run_dir / "eval_log.jsonl", max_points=120)

        web_video = None
        web_poster = None
        src_mp4 = VIDEOS_DIR / "advanced" / f"{vid}.mp4"
        if src_mp4.exists():
            shutil.copy2(src_mp4, web_vid_dir / src_mp4.name)
            web_video = f"videos/advanced/{src_mp4.name}"
        src_poster = VIDEOS_DIR / "advanced" / f"poster_{vid}.jpg"
        if src_poster.exists():
            shutil.copy2(src_poster, web_asset_dir / src_poster.name)
            web_poster = f"assets/advanced/{src_poster.name}"

        iterations.append(
            {
                **summary,
                "color": VERSION_COLORS.get(vid, "#38bdf8"),
                "train_log": train_log,
                "eval_log": eval_log,
                "web_video": web_video,
                "web_poster": web_poster,
            }
        )

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "target_pipes": 200,
        "hardware": hardware,
        "assets": {k: f"assets/advanced/{v}" for k, v in showcase_assets.items()},
        "mechanics": {
            "dual_channel_prob": "10%（三段式双通道，含炸弹/香蕉）；90% 单通道彩色柱",
            "pipe_colors": "50% 绿 (1.0× 常速) · 25% 红 (1.4× 加速) · 25% 蓝 (0.7× 减速)",
            "bomb_rule": "仅双通道出现，每柱最多 1 个通道含炸弹（触碰即死，保证必有安全通道）",
            "banana_rule": "仅双通道出现，可占 1 或 2 个安全通道（触碰 +1 额外分）",
        },
        "iterations": iterations,
    }

    json_path = web_data_dir / "advanced_data.json"
    js_path = web_data_dir / "advanced_data.js"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    js_path.write_text(f"window.FLAPPY_ADVANCED_DATA={compact};\n", encoding="utf-8")
    print(f"[build_advanced_report] Wrote {js_path} ({len(iterations)} iterations).")
    return WEB_DIR / "advanced.html"


if __name__ == "__main__":
    out = build_advanced_report()
    print(f"[build_advanced_report] Open at: http://127.0.0.1:8765/advanced.html ({out})")
