"""Iteration V3 Counterpart (Off-Policy): CoordConv + IMPALA Double Dueling DQN."""

from advanced.trainer import run_d3qn_iteration


def main() -> None:
    run_d3qn_iteration(
        version_id="v3_dqn",
        title="V3 · IMPALA-D3QN (Off-Policy)",
        subtitle="Off-Policy 对照组：同款 96×96 CoordConv-IMPALA 视觉骨干 + Double Dueling Q + 课程经验回放",
        hypothesis=(
            "使用与终极 On-Policy (V3 PPO) 完全相同的 96×96 4 阶段 CoordConv-IMPALA 视觉主干与两阶段课程学习"
            "（dual_prob: 35% → 10%），结合 Double + Dueling Q-Learning、uint8 经验回放与学习率退火，"
            "在进阶复杂视觉环境中横向对比 Off-Policy 与 On-Policy 的 200 管通关实力与样本效率。"
        ),
        changes=[
            "采用与 V3-PPO 完全一致的 96×96 RGB 4 帧堆叠 + CoordConv + 4 阶段 IMPALA ResNet (202 万参数)",
            "输出头使用 Dueling V(s) + A(s,a) 双流结构 + Double DQN 目标解耦 + Polyak 软更新 (τ=0.008)",
            "两阶段课程学习（0→90k 步 35% 双通道特训 → 90k→180k 步回归 10% 目标分布）",
            "采用 batch=96 / train_freq=8 + ε_end=0.04 + 学习率退火 (2e-4 → 3e-5)，兼顾吞吐与无漂移收敛",
        ],
        frame_size=96,
        total_steps=180_000,
        curriculum=[
            (90_000, 0.35, 0.65),
            (180_000, 0.10, 0.65),
        ],
        num_envs=8,
        buffer_size=45_000,
        batch_size=96,
        train_freq=8,
        lr=2.0e-4,
        lr_end=3.0e-5,
        tau=0.008,
        eps_decay_steps=80_000,
        eps_end=0.04,
        banana_bonus_reward=2.0,
        eval_interval=30_000,
        seed=505,
    )


if __name__ == "__main__":
    main()
