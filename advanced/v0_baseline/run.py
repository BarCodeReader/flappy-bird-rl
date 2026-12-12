"""Iteration V0: Direct Part 1 Baseline Transfer (Nature-CNN 84x84 PPO on Advanced Flappy Bird)."""

from advanced.trainer import run_ppo_iteration


def main() -> None:
    run_ppo_iteration(
        version_id="v0_baseline",
        title="V0 · Part 1 Baseline Transfer",
        subtitle="Nature-CNN (12×84×84) + 标准 PPO 直接迁移至满配进阶环境（无课程学习）",
        hypothesis=(
            "直接将第一部分最稳健的 Nature-CNN PPO 迁移至含红蓝变速、10% 三段式双通道、炸弹与香蕉的进阶环境，"
            "测试经典 8×8 stride-4 卷积主干与直接 10% 稀疏双通道采样在复杂场景下的真实瓶颈。"
        ),
        changes=[
            "沿用 Part 1 Nature-DQN 3 层卷积主干（8×8/4 → 4×4/2 → 3×3/1 → 512-D）",
            "沿用 12×84×84 RGB 4 帧堆叠与共享 Actor/Critic 特征层",
            "直接在目标分布（10% 双通道、50% 绿 / 25% 红 / 25% 蓝）上从头训练 350k 步",
        ],
        arch="nature",
        frame_size=84,
        total_steps=350_000,
        curriculum=[(350_000, 0.10, 0.65)],
        lr=2.5e-4,
        lr_end=3.0e-5,
        ent_coef=0.025,
        ent_coef_end=0.005,
        eval_interval=50_000,
        seed=101,
    )


if __name__ == "__main__":
    main()
