/* Interactive Widgets, KaTeX Boot & ScrollSpy for Part 3 (algorithms.html) */

(function () {
  // 1. Render KaTeX equations gracefully if loaded
  function bootKaTeX() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    }
  }
  window.addEventListener("load", bootKaTeX);

  // 2. Interactive Widget 1: Gamma Horizon & Flappy Bird Pipe Weight Simulator
  function initGammaWidget() {
    const slider = document.getElementById("gamma-slider");
    const valEl = document.getElementById("gamma-val");
    const statsEl = document.getElementById("gamma-stats");
    const box = document.getElementById("gamma-chart");
    if (!slider || !box) return;

    function draw() {
      const g = parseFloat(slider.value);
      valEl.textContent = g.toFixed(3);
      const effSteps = 1 / (1 - g);
      const effPipes = effSteps / 18;
      // Average per-step reward during survival (~0.05 alive + 2.0 / 18 pipe pass ≈ 0.1611)
      const qStar = (0.05 + 2.0 / 18.0) / (1 - g);
      statsEl.textContent = `有效视野: ${effSteps.toFixed(0)} 步 (~${effPipes.toFixed(1)} 柱) · 理论 Q* ≈ ${qStar.toFixed(1)}`;

      const width = Math.max(460, box.clientWidth || 720);
      const height = 175;
      const pad = { top: 20, right: 20, bottom: 32, left: 48 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const pipes = [1, 2, 3, 4, 5, 6, 7, 8];
      const barW = Math.min(54, plotW / pipes.length - 16);
      let svg = "";

      for (let i = 0; i <= 4; i++) {
        const y = pad.top + plotH - (i / 4) * plotH;
        svg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#1e293b"/>`;
        svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5">${i * 25}%</text>`;
      }

      pipes.forEach((p, idx) => {
        const weight = Math.pow(g, p * 18); // ~18 agent steps per pipe
        const cx = pad.left + ((idx + 0.5) * plotW) / pipes.length;
        const bh = Math.max(2, weight * plotH);
        const by = pad.top + plotH - bh;
        const color = weight > 0.5 ? "#34d399" : weight > 0.2 ? "#38bdf8" : "#64748b";
        svg += `<rect x="${cx - barW / 2}" y="${by}" width="${barW}" height="${bh}" rx="5" fill="${color}"/>`;
        svg += `<text x="${cx}" y="${by - 5}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">${(weight * 100).toFixed(0)}%</text>`;
        svg += `<text x="${cx}" y="${height - 10}" text-anchor="middle" fill="#94a3b8" font-size="11">第 ${p} 柱</text>`;
      });

      box.innerHTML = `<svg viewBox="0 0 ${width} ${height}" style="width:100%;height:100%">${svg}</svg>`;
    }

    slider.addEventListener("input", draw);
    window.addEventListener("resize", draw);
    draw();
  }

  // 3. Interactive Widget 2: PPO Clipped Surrogate Objective Visualizer
  function initPPOClipWidget() {
    const epsSlider = document.getElementById("ppo-eps-slider");
    const epsVal = document.getElementById("ppo-eps-val");
    const advBtns = document.querySelectorAll("#ppo-adv-switch button");
    const box = document.getElementById("ppo-clip-chart");
    if (!epsSlider || !box) return;

    let advSign = 1;
    advBtns.forEach((b) => {
      b.addEventListener("click", () => {
        advBtns.forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        advSign = parseFloat(b.dataset.adv);
        draw();
      });
    });

    function draw() {
      const eps = parseFloat(epsSlider.value);
      epsVal.textContent = eps.toFixed(2);

      const width = Math.max(460, box.clientWidth || 720);
      const height = 210;
      const pad = { top: 22, right: 24, bottom: 34, left: 52 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const rMin = 0.4, rMax = 1.6;
      const yMin = -1.7, yMax = 1.7;
      const sx = (r) => pad.left + ((r - rMin) / (rMax - rMin)) * plotW;
      const sy = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

      // Trust region band [1-eps, 1+eps]
      const xLo = sx(1 - eps), xHi = sx(1 + eps), xMid = sx(1.0);
      let svg = `<rect x="${xLo}" y="${pad.top}" width="${xHi - xLo}" height="${plotH}" fill="rgba(52,211,153,0.10)"/>`;

      // Grid lines
      [-1.5, -1.0, 0, 1.0, 1.5].forEach((yv) => {
        const y = sy(yv);
        svg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="${yv === 0 ? "#475569" : "#1e293b"}"/>`;
        svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5">${yv.toFixed(1)}</text>`;
      });

      [0.5, 1 - eps, 1.0, 1 + eps, 1.5].forEach((rv) => {
        const x = sx(rv);
        const isBound = Math.abs(rv - (1 - eps)) < 1e-4 || Math.abs(rv - (1 + eps)) < 1e-4;
        svg += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${height - pad.bottom}" stroke="${isBound ? "#34d399" : "#334155"}" stroke-dasharray="${isBound ? "4,3" : "2,4"}"/>`;
      });
      svg += `<text x="${xLo}" y="${height - 10}" text-anchor="middle" fill="#6ee7b7" font-size="10.5">1−ε (${(1 - eps).toFixed(2)})</text>`;
      svg += `<text x="${xMid}" y="${height - 10}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">r = 1.0</text>`;
      svg += `<text x="${xHi}" y="${height - 10}" text-anchor="middle" fill="#6ee7b7" font-size="10.5">1+ε (${(1 + eps).toFixed(2)})</text>`;

      // Unclipped line r * A
      const unclipped = [];
      const clipped = [];
      for (let i = 0; i <= 120; i++) {
        const r = rMin + (i / 120) * (rMax - rMin);
        const s1 = r * advSign;
        const rClip = Math.max(1 - eps, Math.min(1 + eps, r));
        const s2 = rClip * advSign;
        const lClip = Math.min(s1, s2);
        unclipped.push(`${i === 0 ? "M" : "L"}${sx(r).toFixed(1)},${sy(s1).toFixed(1)}`);
        clipped.push(`${i === 0 ? "M" : "L"}${sx(r).toFixed(1)},${sy(lClip).toFixed(1)}`);
      }

      svg += `<path d="${unclipped.join(" ")}" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="5,4"/>`;
      svg += `<path d="${clipped.join(" ")}" fill="none" stroke="#34d399" stroke-width="3" stroke-linejoin="round"/>`;

      // Annotations
      const flatNote = advSign > 0 ? "r > 1+ε：平台截断（梯度=0，禁止过度奖励）" : "r < 1−ε：平台截断（梯度=0，禁止过度惩罚）";
      svg += `<text x="${pad.left + 8}" y="${pad.top + 14}" fill="#94a3b8" font-size="11">虚线：未裁剪 r(θ)·Â　　</text>`;
      svg += `<text x="${pad.left + 150}" y="${pad.top + 14}" fill="#6ee7b7" font-size="11" font-weight="700">实线：L_CLIP · ${flatNote}</text>`;

      box.innerHTML = `<svg viewBox="0 0 ${width} ${height}" style="width:100%;height:100%">${svg}</svg>`;
    }

    epsSlider.addEventListener("input", draw);
    window.addEventListener("resize", draw);
    draw();
  }

  // 4. Interactive Widget 3: 6-Axis Capability Radar Chart
  function initRadarChart() {
    const togglesEl = document.getElementById("radar-toggles");
    const box = document.getElementById("radar-chart");
    if (!togglesEl || !box) return;

    const axes = ["样本效率", "训练稳定性", "课程适应力", "实现简洁度", "Part 1 实测", "Part 2 上限"];
    const algos = [
      { id: "ppo", name: "CNN-PPO", color: "#38bdf8", vals: [68, 96, 98, 72, 95, 98], on: true },
      { id: "dqn", name: "CNN-DQN", color: "#fb7185", vals: [90, 82, 62, 85, 99, 72], on: true },
      { id: "d3qn", name: "CNN-D3QN", color: "#f59e0b", vals: [96, 70, 66, 70, 78, 76], on: true },
      { id: "a2c", name: "CNN-A2C", color: "#a78bfa", vals: [62, 66, 80, 82, 60, 62], on: false },
      { id: "reinforce", name: "REINFORCE", color: "#34d399", vals: [20, 32, 40, 98, 18, 12], on: false },
    ];

    togglesEl.innerHTML = algos
      .map(
        (a) =>
          `<button class="algo-pill ${a.on ? "" : "off"}" data-id="${a.id}">
            <span class="algo-dot" style="background:${a.color};margin:0"></span>${a.name}
          </button>`
      )
      .join("");

    togglesEl.querySelectorAll(".algo-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = algos.find((a) => a.id === btn.dataset.id);
        if (!item) return;
        const activeCount = algos.filter((a) => a.on).length;
        if (item.on && activeCount === 1) return;
        item.on = !item.on;
        btn.classList.toggle("off", !item.on);
        draw();
      });
    });

    function draw() {
      const size = 340;
      const cx = 195, cy = 172, R = 118;
      const n = axes.length;
      const pt = (i, frac) => {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / n;
        return [cx + Math.cos(ang) * R * frac, cy + Math.sin(ang) * R * frac];
      };

      let svg = "";
      // Concentric rings
      [0.25, 0.5, 0.75, 1.0].forEach((f) => {
        const poly = axes.map((_, i) => pt(i, f).map((v) => v.toFixed(1)).join(",")).join(" ");
        svg += `<polygon points="${poly}" fill="none" stroke="#1e293b" stroke-width="1"/>`;
      });
      // Spokes & labels
      axes.forEach((lbl, i) => {
        const [x, y] = pt(i, 1.0);
        const [lx, ly] = pt(i, 1.21);
        svg += `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#334155" stroke-width="1"/>`;
        svg += `<text x="${lx.toFixed(1)}" y="${(ly + 4).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="700">${lbl}</text>`;
      });

      // Algorithm polygons
      algos
        .filter((a) => a.on)
        .forEach((a) => {
          const poly = a.vals.map((v, i) => pt(i, v / 100).map((c) => c.toFixed(1)).join(",")).join(" ");
          svg += `<polygon points="${poly}" fill="${a.color}28" stroke="${a.color}" stroke-width="2.2"/>`;
          a.vals.forEach((v, i) => {
            const [x, y] = pt(i, v / 100);
            svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.2" fill="${a.color}"/>`;
          });
        });

      box.innerHTML = `<svg viewBox="0 0 390 ${size}" style="width:100%;height:100%">${svg}</svg>`;
    }

    draw();
  }

  // 5. ScrollSpy for Left Sidebar TOC
  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll("#sidebar-toc .sidebar-link"));
    if (!links.length) return;
    const sections = links.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);
    const onScroll = () => {
      let cur = sections[0]?.id;
      const offset = window.scrollY + 140;
      for (const s of sections) {
        if (s.offsetTop <= offset) cur = s.id;
      }
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === `#${cur}`));
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // 6. Interactive GAE(lambda) Bias-Variance Explorer
  function initGaeWidget() {
    const slider = document.getElementById("gae-lambda-slider");
    const valEl = document.getElementById("gae-lambda-val");
    const chipEl = document.getElementById("gae-regime-chip");
    const barsEl = document.getElementById("gae-bars");
    const metersEl = document.getElementById("gae-meters");
    if (!slider || !barsEl || !metersEl) return;

    const gamma = 0.99;

    function update() {
      const lam = parseFloat(slider.value);
      valEl.textContent = lam.toFixed(2);

      let regime = "平滑折中区";
      let regimeColor = "#cbd5e1";
      if (lam <= 0.05) {
        regime = "TD(0)：极低方差 · 高自举偏差";
        regimeColor = "#38bdf8";
      } else if (lam >= 0.90 && lam <= 0.96) {
        regime = "黄金平衡点（本项目 A2C/PPO 默认 λ=0.95）";
        regimeColor = "#34d399";
      } else if (lam >= 0.97) {
        regime = "近 Monte Carlo：极低偏差 · 高方差（趋近 REINFORCE）";
        regimeColor = "#fb7185";
      }
      chipEl.textContent = regime;
      chipEl.style.color = regimeColor;

      const steps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
      barsEl.innerHTML = steps
        .map((l) => {
          const w = l === 0 ? 1.0 : Math.pow(gamma * lam, l);
          const h = Math.max(3, Math.round(w * 96));
          const pct = Math.round(w * 100);
          const color = l === 0 ? "#a78bfa" : w > 0.5 ? "#34d399" : w > 0.2 ? "#38bdf8" : "#475569";
          return `
            <div class="gamma-col">
              <div class="gamma-pct">${pct}%</div>
              <div class="gamma-bar" style="height:${h}px;background:${color};"></div>
              <div class="gamma-lbl">δ(t+${l})</div>
            </div>`;
        })
        .join("");

      const biasPct = Math.round((1 - Math.pow(lam, 1.35)) * 90 + 6);
      const varPct = Math.round(Math.pow(lam, 1.8) * 88 + 10);
      const effDepth = lam >= 0.999 ? 100 : Math.round(1 / (1 - gamma * lam));

      metersEl.innerHTML = `
        <div class="gae-meter-box">
          <div class="gae-meter-head"><span>自举偏差 (Bias)</span><strong style="color:#38bdf8">${biasPct}%</strong></div>
          <div class="gae-meter-track"><div class="gae-meter-fill" style="width:${biasPct}%;background:#38bdf8;"></div></div>
        </div>
        <div class="gae-meter-box">
          <div class="gae-meter-head"><span>梯度方差 (Variance)</span><strong style="color:#fb7185">${varPct}%</strong></div>
          <div class="gae-meter-track"><div class="gae-meter-fill" style="width:${varPct}%;background:#fb7185;"></div></div>
        </div>
        <div class="gae-meter-box">
          <div class="gae-meter-head"><span>有效信用分配深度</span><strong style="color:#34d399">≈ ${effDepth} 步 (~${(effDepth / 18).toFixed(1)} 柱)</strong></div>
          <div class="gae-meter-track"><div class="gae-meter-fill" style="width:${Math.min(100, effDepth)}%;background:#34d399;"></div></div>
        </div>`;
    }

    slider.addEventListener("input", update);
    update();
  }

  // 7. Authentic Code Walkthroughs (Math <-> Repo PyTorch Code)
  function initCodeWalkthroughs() {
    const shared = window.FLAPPY_SHARED;
    if (!shared) return;

    shared.renderCodeTabs(document.getElementById("code-dqn"), [
      {
        label: "DQNAgent.update() · Bellman TD + Huber",
        file: "dqn/agent.py",
        startLine: 110,
        endLine: 133,
        mappings: [
          { math: "Q_θ(s, a)", note: "L114 gather 当前动作 Q 值" },
          { math: "y_t^DQN", note: "L117–118 目标网络取 max Q" },
          { math: "Huber Loss", note: "L120 smooth_l1_loss 抗异常梯度" },
          { math: "θ⁻ ← θ", note: "L127–128 硬同步目标网络" },
        ],
        code: `def update(self) -> dict[str, float]:
    obs, actions, rewards, next_obs, dones = self.buffer.sample(self.cfg.batch_size, self.device)

    q_values = self.q_net(obs)
    q_sa = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_max = self.target_net(next_obs).max(dim=1).values
        target = rewards + self.cfg.gamma * (1.0 - dones) * next_q_max

    loss = F.smooth_l1_loss(q_sa, target)
    self.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.max_grad_norm)
    self.optimizer.step()

    self.grad_steps += 1
    if self.grad_steps % self.cfg.target_update_freq == 0:
        self.target_net.load_state_dict(self.q_net.state_dict())

    return {"td_loss": float(loss.item()), "mean_q": float(q_sa.mean().item())}`,
      },
    ]);

    shared.renderCodeTabs(document.getElementById("code-d3qn"), [
      {
        label: "1. Dueling 双流聚合 V + (A - Ā)",
        file: "d3qn/agent.py",
        startLine: 28,
        endLine: 44,
        mappings: [
          { math: "V_θ(s)", note: "L29–33 标量状态价值流" },
          { math: "A_θ(s, a)", note: "L34–38 动作优势流" },
          { math: "V + (A - Ā)", note: "L44 均值中心化保证可辨识性" },
        ],
        code: `self.backbone = FlappyCNNBackbone(in_channels=in_channels, feature_dim=feature_dim)
self.value_stream = nn.Sequential(
    orthogonal_init(nn.Linear(feature_dim, dueling_hidden)),
    nn.ReLU(inplace=True),
    orthogonal_init(nn.Linear(dueling_hidden, 1), gain=1.0),
)
self.advantage_stream = nn.Sequential(
    orthogonal_init(nn.Linear(feature_dim, dueling_hidden)),
    nn.ReLU(inplace=True),
    orthogonal_init(nn.Linear(dueling_hidden, num_actions), gain=1.0),
)

def forward(self, obs: torch.Tensor) -> torch.Tensor:
    feat = self.backbone(obs)
    val = self.value_stream(feat)
    adv = self.advantage_stream(feat)
    return val + (adv - adv.mean(dim=1, keepdim=True))`,
      },
      {
        label: "2. Double Q 解耦 + Polyak 软更新",
        file: "d3qn/agent.py",
        startLine: 137,
        endLine: 155,
        mappings: [
          { math: "argmax Q_θ", note: "L139 在线网络选最优动作" },
          { math: "Q_{θ⁻}(s', a*)", note: "L140 目标网络评估，消除高估" },
          { math: "θ⁻ ← τθ+(1-τ)θ⁻", note: "L154 lerp_ 平滑软同步" },
        ],
        code: `# Double DQN: online net selects best action, target net evaluates its value
with torch.no_grad():
    best_next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
    next_q = self.target_net(next_obs).gather(1, best_next_actions).squeeze(1)
    target = rewards + self.cfg.gamma * (1.0 - dones) * next_q

loss = F.smooth_l1_loss(q_sa, target)
self.optimizer.zero_grad(set_to_none=True)
loss.backward()
nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.max_grad_norm)
self.optimizer.step()

# Soft Polyak target update
self.grad_steps += 1
tau = self.cfg.tau
with torch.no_grad():
    for p_targ, p_online in zip(self.target_net.parameters(), self.q_net.parameters()):
        p_targ.data.lerp_(p_online.data, tau)`,
      },
    ]);

    shared.renderCodeTabs(document.getElementById("code-onpolicy"), [
      {
        label: "PPO · GAE + Clipped Surrogate（旗舰）",
        file: "ppo/agent.py",
        startLine: 91,
        endLine: 151,
        mappings: [
          { math: "δ_t & GAE(λ)", note: "L91–96 逆序计算优势函数" },
          { math: "r_t(θ)", note: "L135–136 exp(new_logp - old_logp)" },
          { math: "L^CLIP", note: "L142–144 torch.min + clamp 悲观下界" },
          { math: "总损失", note: "L147 pg + c_v·vf - c_e·entropy" },
        ],
        code: `for t in reversed(range(t_steps)):
    next_nonterminal = 1.0 - done_buf[t]
    next_values = next_val if t == t_steps - 1 else val_buf[t + 1]
    delta = rew_buf[t] + self.cfg.gamma * next_values * next_nonterminal - val_buf[t]
    last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonterminal * last_gae
    advantages[t] = last_gae
returns = advantages + val_buf

# 4 Epochs × 5 Minibatches 近端信任域更新
for _ in range(self.cfg.ppo_epochs):
    np.random.shuffle(inds)
    for mb_idx in np.array_split(inds, self.cfg.num_minibatches):
        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
        logits, new_val = self.net(mb_obs)
        dist = Categorical(logits=logits)
        new_logp = dist.log_prob(mb_act)
        entropy = dist.entropy().mean()

        log_ratio = new_logp - mb_old_logp
        ratio = log_ratio.exp()
        surr1 = ratio * mb_adv
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef) * mb_adv
        pg_loss = -torch.min(surr1, surr2).mean()
        vf_loss = F.smooth_l1_loss(new_val, mb_ret)

        loss = pg_loss + self.cfg.vf_coef * vf_loss - ent_coef * entropy`,
      },
      {
        label: "A2C · GAE 单步同步更新",
        file: "a2c/agent.py",
        startLine: 90,
        endLine: 119,
        mappings: [
          { math: "GAE(0.95)", note: "L90–95 16 步并行 Rollout 计算优势" },
          { math: "L_A2C", note: "L112–114 无 Clip、每批仅更新 1 次" },
        ],
        code: `for t in reversed(range(t_steps)):
    next_nonterminal = 1.0 - done_buf[t]
    next_values = next_val if t == t_steps - 1 else val_buf[t + 1]
    delta = rew_buf[t] + self.cfg.gamma * next_values * next_nonterminal - val_buf[t]
    last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * next_nonterminal * last_gae
    advantages[t] = last_gae
returns = advantages + val_buf

b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)
logits, values = self.net(b_obs)
dist = Categorical(logits=logits)
log_probs = dist.log_prob(b_act)
entropy = dist.entropy().mean()

policy_loss = -(log_probs * b_adv).mean()
value_loss = F.smooth_l1_loss(values, b_ret)
loss = policy_loss + self.cfg.vf_coef * value_loss - ent_coef * entropy`,
      },
      {
        label: "REINFORCE · 蒙特卡洛回报 + EMA 基线",
        file: "reinforce/agent.py",
        startLine: 62,
        endLine: 106,
        mappings: [
          { math: "G_t", note: "L62–68 整局结束后逆序累加折扣回报" },
          { math: "G_t - b", note: "L102–106 EMA 滑动基线无偏降方差" },
        ],
        code: `def compute_mc_returns(self, rewards: list[float]) -> np.ndarray:
    g = 0.0
    returns = np.empty(len(rewards), dtype=np.float32)
    for t in reversed(range(len(rewards))):
        g = rewards[t] + self.cfg.gamma * g
        returns[t] = g
    return returns

# 更新 EMA 基线并标准化优势（无 Critic 网络）
batch_mean = float(ret_arr.mean())
m = self.cfg.baseline_momentum
self.running_baseline = m * self.running_baseline + (1.0 - m) * batch_mean

advantages = ret_arr - self.running_baseline
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)`,
      },
    ]);

    shared.renderCodeTabs(document.getElementById("code-vision"), [
      {
        label: "Gen 3 · 4 阶段紧凑型 CoordConv-IMPALA（终版）",
        file: "advanced/networks.py",
        startLine: 214,
        endLine: 243,
        mappings: [
          { math: "CoordConv (+XY)", note: "L214–216 预计算 [-1,1] 空间坐标通道" },
          { math: "4×IMPALA Stage", note: "L218–225 96→48→24→12→6 残差下采样" },
          { math: "LayerNorm", note: "L232–233 稳定红/蓝/绿颜色特征分布" },
        ],
        code: `ys = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, frame_size, 1).expand(1, 1, frame_size, frame_size)
xs = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, 1, frame_size).expand(1, 1, frame_size, frame_size)
self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

self.stages = nn.Sequential(
    _ImpalaStage(in_channels + 2, 32),  # 96 -> 48
    _ImpalaStage(32, 64),               # 48 -> 24
    _ImpalaStage(64, 64),               # 24 -> 12
    _ImpalaStage(64, 64),               # 12 -> 6  (flat_dim = 2304, 瘦身 3.3x)
    nn.ReLU(inplace=True),
    nn.Flatten(),
)
self.fc = nn.Sequential(
    orthogonal_init(nn.Linear(flat_dim, feature_dim)),
    nn.LayerNorm(feature_dim),
    nn.ReLU(inplace=True),
)

def forward(self, obs: torch.Tensor) -> torch.Tensor:
    x = obs.float().div_(255.0) if obs.dtype == torch.uint8 else obs.float()
    coords = self.coord_grid.expand(x.shape[0], -1, -1, -1)
    return self.fc(self.stages(torch.cat([x, coords], dim=1)))`,
      },
      {
        label: "IMPALA 残差块 (_ImpalaResBlock + Stage)",
        file: "advanced/networks.py",
        startLine: 39,
        endLine: 66,
        mappings: [
          { math: "3×3 + MaxPool", note: "L56–57 保留小目标（炸弹/香蕉）边缘" },
          { math: "x + F(x)", note: "L50 残差跳连避免深层梯度消失" },
        ],
        code: `class _ImpalaResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = orthogonal_init(nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1))
        self.conv2 = orthogonal_init(nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(F.relu(self.conv1(F.relu(x))))
        return x + out

class _ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = orthogonal_init(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1))
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = _ImpalaResBlock(out_ch)
        self.res2 = _ImpalaResBlock(out_ch)`,
      },
      {
        label: "Gen 1 · Part 1 Nature-DQN 3 层 CNN",
        file: "common/cnn.py",
        startLine: 32,
        endLine: 56,
        mappings: [
          { math: "12×84×84", note: "4 帧 RGB 彩色堆叠防灰度隐身" },
          { math: "512-D Latent", note: "L43 展平 3136 → 512 维视觉表征" },
        ],
        code: `self.conv = nn.Sequential(
    orthogonal_init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)),
    nn.ReLU(inplace=True),
    orthogonal_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
    nn.ReLU(inplace=True),
    orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
    nn.ReLU(inplace=True),
    nn.Flatten(),
)
# 84x84 -> 20x20 -> 9x9 -> 7x7 => 64 * 7 * 7 = 3136
self.fc = nn.Sequential(
    orthogonal_init(nn.Linear(64 * 7 * 7, feature_dim)),
    nn.ReLU(inplace=True),
)`,
      },
    ]);
  }

  initGammaWidget();
  initGaeWidget();
  initPPOClipWidget();
  initRadarChart();
  initCodeWalkthroughs();
  initScrollSpy();
  if (window.FLAPPY_SHARED) {
    window.FLAPPY_SHARED.mountGiscusComments("giscus-comments", "Part 3 · 算法数学原理、架构与综合对比");
  }
})();
