# Flappy Bird · CNN Deep RL Benchmark

端到端 **纯视觉 CNN 深度强化学习** Flappy Bird 项目，系统实现并横向对比 5 大经典 **Off-Policy** 与 **On-Policy** 深度强化学习算法，并在 Part 2 中进一步挑战 **红蓝动态变速 + 10% 三段式双通道 + 炸弹/香蕉** 进阶环境，完整记录从 `V0` 到 `V3` 的架构演进。

> 🌐 **在线交互式对比展示页（GitHub Pages）**：
> - Part 1 基础 5 算法对比：https://barcodereader.github.io/flappy-bird-rl/web/index.html
> - Part 2 进阶 200 管演进录：https://barcodereader.github.io/flappy-bird-rl/web/advanced.html
> - Part 3 算法数学与架构全解：https://barcodereader.github.io/flappy-bird-rl/web/algorithms.html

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

### 5. 启动本地 Range 网页服务（含 Part 1 基础对比 · Part 2 进阶演进录 · Part 3 算法原理）

```bash
python -m scripts.build_report
python -m advanced.build_advanced_report
python -m scripts.serve_web
# Part 1 基础 5 算法对比：http://127.0.0.1:8765/
# Part 2 进阶 200 管演进录：http://127.0.0.1:8765/advanced.html
# Part 3 算法数学与架构全解：http://127.0.0.1:8765/algorithms.html
```

## Part 2 · 进阶挑战（`advanced/`）

在经典版之上新增：
- **红/蓝/绿彩色变速柱子**：50% 绿 (1.0×) · 25% 红 (加速 1.4×) · 25% 蓝 (减速 0.7×)
- **10% 三段式双通道柱子**：上/下双通道，随机生成 **即死炸弹（最多占 1 通道）** 与 **+1 分香蕉（占 1~2 通道）**
- **完整 5 版演进实验**：`v0_baseline/` → `v1_vision/` → `v2_curriculum/` → `v3_ppo/`（On-Policy 终版，均分 81.3 管 / 最高 216 管 / 100% 炸弹回避 / 97.6% 香蕉收集 / 200 管通关 MP4）+ `v3_dqn/`（Off-Policy IMPALA-D3QN 对照组）

