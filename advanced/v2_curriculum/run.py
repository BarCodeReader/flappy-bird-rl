"""Iteration V2: Curriculum Learning for Rare 10% Dual-Channel Bombs & Bananas."""

from advanced.trainer import run_ppo_iteration


def main() -> None:
    run_ppo_iteration(
        version_id="v2_curriculum",
        title="V2 · Curriculum Learning PPO",
        subtitle="3 阶段课程学习（双通道占比 45% → 25% → 10%）解决稀有炸弹/香蕉样本稀疏痛点",
        hypothesis=(
            "由于目标环境中双通道柱子仅占 10%，直接训练会导致 Agent 90% 精力花在单通道飞行上，"
            "极少见到炸弹与香蕉。通过 3 阶段课程学习前期人为提高双通道密度至 45%（样本密度提升 4.5 倍），"
            "强迫 CNN 彻底掌握“避炸弹 + 主动择道吃香蕉”，随后退火回真实 10% 目标分布。"
        ),
        changes=[
            "视觉主干精简为 4 阶段紧凑型 CoordConv-IMPALA (96→48→24→12→6，参数量从 537 万降至 ~170 万，抗过拟合且提速)",
            "阶段 1（0 → 220k 步）：dual_prob=45%、bomb_prob=70%，高密度特训双通道避弹与吃香蕉",
            "阶段 2（220k → 420k 步）：dual_prob=25%、bomb_prob=65%，平衡单双通道切换与红蓝变速",
            "阶段 3（420k → 650k 步）：dual_prob=10%、bomb_prob=65%，完全对齐真实目标分布精调",
            "提高香蕉奖励权重至 +2.0（与过管同等激励），鼓励安全前提下主动择道收集香蕉",
        ],
        arch="impala_compact",
        frame_size=96,
        total_steps=650_000,
        curriculum=[
            (220_000, 0.45, 0.70),
            (420_000, 0.25, 0.65),
            (650_000, 0.10, 0.65),
        ],
        lr=2.5e-4,
        lr_end=2.5e-5,
        ent_coef=0.024,
        ent_coef_end=0.003,
        banana_bonus_reward=2.0,
        eval_interval=50_000,
        seed=303,
    )


if __name__ == "__main__":
    main()
