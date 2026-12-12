"""Iteration V1: Vision Architecture Upgrade (96x96 CoordConv + IMPALA ResNet + Decoupled Towers)."""

from advanced.trainer import run_ppo_iteration


def main() -> None:
    run_ppo_iteration(
        version_id="v1_vision",
        title="V1 · CoordConv + IMPALA ResNet",
        subtitle="视觉骨干升级：96×96 RGB + CoordConv 空间坐标 + 3 阶段 IMPALA 残差网络 + 策略/价值解耦塔",
        hypothesis=(
            "将 84×84 + 8×8/4 激进下采样替换为 96×96 + 3×3 残差卷积 (IMPALA) + CoordConv (X,Y 坐标通道) + LayerNorm，"
            "同时解耦 Actor/Critic 256-D MLP 塔，显著提升小目标（炸弹/香蕉）边缘识别、双通道定位与红蓝变速状态感知。"
        ),
        changes=[
            "输入分辨率由 84×84 提升至 96×96，并拼接归一化 (X, Y) CoordConv 通道（14×96×96）",
            "以 3 阶段 IMPALA ResNet（3×3 Conv + MaxPool + 双残差块）+ LayerNorm 取代 Nature-CNN",
            "Actor 与 Critic 解耦为独立 256-D MLP 塔，防止变速/炸弹价值波动干扰策略梯度",
            "仍在原生 10% 双通道分布上训练（控制变量，单独验证视觉架构收益）",
        ],
        arch="impala",
        frame_size=96,
        total_steps=450_000,
        curriculum=[(450_000, 0.10, 0.65)],
        lr=2.5e-4,
        lr_end=3.0e-5,
        ent_coef=0.022,
        ent_coef_end=0.004,
        eval_interval=50_000,
        seed=202,
    )


if __name__ == "__main__":
    main()
