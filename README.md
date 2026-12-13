<div align="center">

# 🐦 Flappy Bird · End-to-End Vision CNN Deep RL Benchmark

**纯像素 CNN 端到端深度强化学习基准项目 · 5 大经典 RL 算法横向对比 · 红蓝变速 & 双通道避弹吃蕉 200 管进阶演进录**

[![Live Dashboard](https://img.shields.io/badge/🌐_Live_Dashboard-GitHub_Pages-38bdf8?style=for-the-badge)](https://barcodereader.github.io/flappy-bird-rl/web/index.html)
[![Part 2 Advanced](https://img.shields.io/badge/🚀_Part_2-进阶_200_管演进录-34d399?style=for-the-badge)](https://barcodereader.github.io/flappy-bird-rl/web/advanced.html)
[![Part 3 Theory](https://img.shields.io/badge/📚_Part_3-算法数学与源码图谱-a78bfa?style=for-the-badge)](https://barcodereader.github.io/flappy-bird-rl/web/algorithms.html)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6_MPS-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

## 🎬 实机通关可视化演示（Visual Highlights）

> 💡 **点击任意动图**，即可跳转至在线交互式 **60 FPS 高清 MP4 影院**（支持 `0.25x` 慢放看微操、双屏同步对比、训练曲线与源码对照）。

<table>
  <thead>
    <tr>
      <th align="center">🏆 Part 1 冠军 · CNN-DQN</th>
      <th align="center">🚀 Part 2 总冠军 · V3 IMPALA-PPO</th>
      <th align="center">⚡ Part 2 对照 · V3 IMPALA-D3QN</th>
      <th align="center">🐣 Part 2 起点 · V0 迁移基线</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/index.html#videos">
          <img src="web/assets/readme/demo_part1_dqn.gif" width="205" alt="Part 1 CNN-DQN 200 Pipes Demo" />
        </a>
      </td>
      <td align="center">
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#adv-videos">
          <img src="web/assets/readme/demo_part2_v3_ppo.gif" width="205" alt="Part 2 V3 IMPALA-PPO 200 Pipes Demo" />
        </a>
      </td>
      <td align="center">
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#adv-videos">
          <img src="web/assets/readme/demo_part2_v3_dqn.gif" width="205" alt="Part 2 V3 IMPALA-D3QN Demo" />
        </a>
      </td>
      <td align="center">
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#journal">
          <img src="web/assets/readme/demo_part2_v0_baseline.gif" width="205" alt="Part 2 V0 Baseline Demo" />
        </a>
      </td>
    </tr>
    <tr>
      <td align="center">
        <b>Off-Policy · 经典版</b><br/>
        均分 <b>216.7 管</b> · 8/10 局 ≥200<br/>
        <code>12×84×84 RGB → 512-D CNN</code><br/>
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/index.html#videos">▶ 完整 200 管 MP4</a>
      </td>
      <td align="center">
        <b>On-Policy · 进阶满配版</b><br/>
        <b>100% 避弹 · 97.6% 吃蕉</b><br/>
        最高 <b>216 管</b> · 满 200 管通关<br/>
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#adv-videos">▶ 完整 200 管 MP4</a>
      </td>
      <td align="center">
        <b>Off-Policy · 进阶对照组</b><br/>
        <b>100% 避弹 · 97.4% 吃蕉</b><br/>
        同款 CoordConv-IMPALA 骨干<br/>
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#adv-videos">▶ 双屏同步对比</a>
      </td>
      <td align="center">
        <b>Nature-CNN 直接迁移</b><br/>
        均分仅 <b>3.2 管</b>（最高 11 管）<br/>
        与 V3 形成 <b>25×</b> 架构进化对比<br/>
        <a href="https://barcodereader.github.io/flappy-bird-rl/web/advanced.html#journal">🔍 V0→V3 死因诊断</a>
      </td>
    </tr>
  </tbody>
</table>

### 🌐 三大在线交互式展板（GitHub Pages）

- 📊 **[Part 1 · 基础 5 算法全景对比](https://barcodereader.github.io/flappy-bird-rl/web/index.html)**：可排序排行榜、固定 200 管双屏对比影院、多维交互训练曲线、一键复制复现命令
- 🚀 **[Part 2 · 进阶 200 管演进录](https://barcodereader.github.io/flappy-bird-rl/web/advanced.html)**：`V0 → V1 → V2 → V3-PPO & V3-D3QN` 死因归因、各版本核心代码 Diff 快照、红蓝变速与双通道评测
- 📚 **[Part 3 · 算法数学、架构与源码图谱](https://barcodereader.github.io/flappy-bird-rl/web/algorithms.html)**：KaTeX 数学推导、$\gamma$ 视野 / GAE($\lambda$) / PPO-Clip 三大交互实验、6 维雷达图、公式↔仓库 PyTorch 行号对照

---

## 📊 核心实验结果总览

### Part 1 · 经典 Flappy Bird 五大 CNN 深度 RL 基准（10 局贪心评估 · 250 管上限）

| 排名 | 算法 | 策略范式 | 评估均分 (Mean ± Std) | 最高过管 | 200 管达成 | 录屏成绩 | 训练步数 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **CNN-DQN** | `Off-Policy` | **216.7 ± 71.9** | **250** | ✅ 8/10 局 | **200 / 200** | 250k |
| **#2** | **CNN-PPO** | `On-Policy` | **206.7 ± 77.5** | **250** | ✅ 7/10 局 | **200 / 200** | 640k |
| **#3** | **CNN-D3QN** | `Off-Policy` | **91.4 ± 63.8** | **202** | ✅ (50k 破百) | **200 / 200** | 250k |
| **#4** | **CNN-A2C** | `On-Policy` | **40.6 ± 24.5** | 89 (训练峰值 250) | — | 133 / 200 | 750k |
| **#5** | **CNN-REINFORCE** | `On-Policy` | **1.1 ± 0.3** | 2 | — | 2 / 200 | 600k |

### Part 2 · Flappy Bird Pro 进阶架构演进（12 局统一目标分布：10% 三段双通道 · 50% 绿 / 25% 红 / 25% 蓝）

| 迭代版本 | 范式 | 视觉输入 & 骨干 | 平均过管 | 最高过管 | 炸弹回避率 | 香蕉收集率 | 200 管录屏 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **V0 · Baseline** | `PPO` | `12×84×84` Nature-CNN (1.70M) | 3.2 ± 3.2 | 11 | — | — | 11 / 200 |
| **V1 · Vision** | `PPO` | `14×96×96` CoordConv + 3-Stage IMPALA (5.38M) | 56.3 ± 67.0 | **247** | 97.8% | 83.6% | ✅ **200 / 200** |
| **V2 · Curriculum** | `PPO` | `14×96×96` 4-Stage Compact IMPALA + 双通道课程 | 59.3 ± 52.8 | 172 | **100.0%** | 88.7% | 134 / 200 |
| **🏆 V3 · Final PPO** | `PPO` | **热启动 V2 + 55% 红管高速特训 + Clip=0.08** | **81.3 ± 64.9** | **216** | **100.0%** (74/74) | **97.6%** (82/84) | ✅ **200 / 200** |
| **⚡ V3 · IMPALA-D3QN** | `D3QN` | `14×96×96` 4-Stage Compact IMPALA + Double Dueling | 36.8 ± 33.4 | 100 | **100.0%** (28/28) | **97.4%** (38/39) | 100 / 200 |

---

## 🧠 纯视觉管线与进阶环境机制

- **彻底告别灰度迷彩**：Flappy Bird 蓝天灰度亮度 `159.0` vs 绿柱 `151.8`（转灰度几乎隐身），本项目全程保留 **4 帧 RGB 彩色堆叠**（`12×84×84` → Part 2 升级为 `14×96×96` + CoordConv XY 坐标网格），零隐藏状态坐标、100% 纯像素决策。
- **进阶三大机制**：红柱（25%，触发 `1.4×` 加速）、蓝柱（25%，触发 `0.7×` 减速）、10% 三段式双通道柱子（炸弹最多占 1 通道触碰即死，香蕉占 1~2 安全通道 `+1` 分）。

<p align="center">
  <img src="web/assets/advanced/adv_mechanics_strip.png" width="760" alt="Part 2 Red Turbo, Blue Slow-Mo, and Dual-Channel Bomb & Banana Mechanics" />
</p>

---

## 📁 目录结构

```text
flappy-bird-rl/
├── requirements.txt       # 统一 Python 依赖
├── environment.yml        # Conda 环境定义 (flappy-rl)
├── common/                # 共享视觉环境、512-D CNN 编码器、MP4 录屏与日志模块
├── dqn/                   # [Off-Policy] CNN-DQN
├── d3qn/                  # [Off-Policy] CNN-Double Dueling DQN
├── reinforce/             # [On-Policy]  CNN-REINFORCE (Monte Carlo + EMA Baseline)
├── a2c/                   # [On-Policy]  CNN-A2C (Advantage Actor-Critic + GAE)
├── ppo/                   # [On-Policy]  CNN-PPO (Proximal Policy Optimization)
├── advanced/              # Part 2 进阶环境 (env.py / networks.py / trainer.py / v0~v3)
├── scripts/               # 批量调度、实时弹窗观战与本地 Range 网页服务
└── web/                   # Part 1 / Part 2 / Part 3 交互式网页、源码展板与实机视频
```

---

## 🚀 快速开始

### 1. 创建并激活 Conda 环境

```bash
conda create -n flappy-rl python=3.11 -y
conda activate flappy-rl
pip install -r requirements.txt
```

### 2. 训练单个算法（Part 1 & Part 2）

```bash
# Part 1 经典 5 算法
python -m dqn.train
python -m ppo.train
python -m d3qn.train
python -m a2c.train
python -m reinforce.train

# Part 2 进阶架构演进 (V0 -> V1 -> V2 -> V3)
python -m advanced.v3_ppo.run
python -m advanced.v3_dqn.run
```

### 3. 评估并录制固定 200 管道 MP4 / 实时弹窗观战

```bash
python -m ppo.eval --episodes 10 --target-pipes 200 --record
python -m scripts.watch --algo ppo --render
```

### 4. 启动本地多页交互式展板

```bash
python -m scripts.build_report
python -m advanced.build_advanced_report
python -m scripts.serve_web
# Part 1 基础 5 算法对比：http://127.0.0.1:8765/
# Part 2 进阶 200 管演进录：http://127.0.0.1:8765/advanced.html
# Part 3 算法数学与架构全解：http://127.0.0.1:8765/algorithms.html
```
