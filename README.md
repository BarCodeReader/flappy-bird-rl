# Flappy Bird · CNN Deep RL Benchmark

端到端 **纯视觉 CNN 深度强化学习** Flappy Bird 项目，系统实现并横向对比 5 大经典 **Off-Policy** 与 **On-Policy** 深度强化学习算法。

## 核心特点

- **纯 CNN 视觉输入**：直接读取 Pygame 实时渲染的 Flappy Bird 画面，裁剪有效飞行区域并转为 `12×84×84` 连续 4 帧 RGB 彩色堆叠（`84,672` 维像素输入，保留绿色管道与蓝天的高对比度），经 3 层 Nature-DQN 风格 CNN 提取 **512 维** 视觉特征向量（远高于 64 维要求）。
- **5 大经典深度 RL 算法**（每个算法独立文件夹）：
  - **Off-Policy**：`dqn/`（CNN-DQN）、`d3qn/`（CNN-Double Dueling DQN）
  - **On-Policy**：`reinforce/`（CNN-REINFORCE with Baseline）、`a2c/`（CNN-A2C）、`ppo/`（CNN-PPO）
- **高分实战与 MP4 录制**：面向 **200+ 管道** 目标工程调优，支持固定 200 管道 H.264 MP4 实机界面录屏与自适应加速播放。
- **交互式对比展示网页**：`web/index.html` 一键聚合训练曲线、样本效率、200 管道 MP4 同屏对比及超参数明细。

## 目录结构

```text
flappy-bird-rl/
├── requirements.txt       # 统一 Python 依赖
├── environment.yml        # Conda 环境定义
├── common/                # 共享视觉环境、512-D CNN 编码器、MP4 录屏与日志模块
├── dqn/                   # [Off-Policy] CNN-DQN
├── d3qn/                  # [Off-Policy] CNN-Double Dueling DQN
├── reinforce/             # [On-Policy]  CNN-REINFORCE (Monte Carlo + Baseline)
├── a2c/                   # [On-Policy]  CNN-A2C (Advantage Actor-Critic + GAE)
├── ppo/                   # [On-Policy]  CNN-PPO (Proximal Policy Optimization)
├── scripts/               # 批量调度、实时弹窗观战与网页报告生成
└── web/                   # 交互式对比展示网页
```

## 快速开始

### 1. 创建并激活 Conda 环境

```bash
conda create -n flappy-rl python=3.11 -y
conda activate flappy-rl
pip install -r requirements.txt
```

### 2. 训练单个算法

```bash
python -m ppo.train
python -m d3qn.train
python -m dqn.train
python -m a2c.train
python -m reinforce.train
```

### 3. 评估并录制固定 200 管道 MP4

```bash
python -m ppo.eval --episodes 10 --target-pipes 200 --record
```

### 4. 实时窗口观战

```bash
python -m scripts.watch --algo ppo --render
```

### 5. 生成并打开对比展示网页

```bash
python -m scripts.build_report
open web/index.html
```
