"""Iteration V3 Final (On-Policy): Targeted Red-Turbo Curriculum + Low-Entropy Precision Polish."""

from common.utils import CHECKPOINTS_DIR
from advanced.trainer import run_ppo_iteration


def main() -> None:
    v2_best = CHECKPOINTS_DIR / "advanced" / "v2_curriculum" / "best_model.pt"
    run_ppo_iteration(
        version_id="v3_ppo",
        title="V3 · Final IMPALA-PPO (On-Policy)",
        subtitle="基于 V2 死因归因（83.3% 死于红加速态）的针对性红管加速特训 + 低熵紧缩 Clip 精调",
        hypothesis=(
            "V2 课程学习已将炸弹回避率推至 100.0%、蓝减速失误清零、香蕉收集率提升至 88.7%，"
            "但 12 局测试中 10/12 (83.3%) 失误集中在红柱 1.4× 加速态，且训练熵停留在 0.158 导致高速起跳偶发抖动。"
            "V3 从 V2 最优权重热启动，先进行 150k 步「50% 红管高密度加速特训」，再回归标准 (50% 绿 / 25% 红 / 25% 蓝) "
            "目标分布配合低熵退火 (0.005 → 0.0005) 与紧缩 Clip=0.08 精调，彻底攻克红加速态并稳定穿越 200+ 柱子。"
        ),
        changes=[
            "从 V2 最优权重 (Eval 93.8 管 / 100% 避弹) 热启动，保留双通道与香蕉视觉表征",
            "阶段 1（0 → 150k 步）：针对性将红柱概率提升至 55% (绿 25% / 红 55% / 蓝 20%)，密集强化 1.4× 高速飞行时序",
            "阶段 2（150k → 350k 步）：回归标准目标分布 (50% 绿 / 25% 红 / 25% 蓝 / 10% 双通道) 稳态精调",
            "大幅压低策略熵 (0.005 → 0.0005)、收紧 PPO Clip=0.08 与学习率 (8e-5 → 1e-5)，消除高速随机抖动",
        ],
        arch="impala_compact",
        frame_size=96,
        total_steps=350_000,
        curriculum=[
            (150_000, 0.12, 0.65, (0.25, 0.55, 0.20)),
            (350_000, 0.10, 0.65, (0.50, 0.25, 0.25)),
        ],
        lr=8.0e-5,
        lr_end=1.0e-5,
        clip_coef=0.08,
        ent_coef=0.005,
        ent_coef_end=0.0005,
        banana_bonus_reward=2.0,
        eval_interval=50_000,
        early_stop_mean_pipes=235.0,
        seed=404,
        init_checkpoint=v2_best,
    )


if __name__ == "__main__":
    main()
