/* Part 2: Advanced Flappy Bird Pro Iterative Lab Journal Dashboard */

(function () {
  const DATA = window.FLAPPY_ADVANCED_DATA;
  if (!DATA) {
    document.body.innerHTML =
      '<div style="padding:40px;color:#f8fafc;font-family:sans-serif;">未找到 advanced_data.js，请先运行 <code>python -m advanced.build_advanced_report</code>。</div>';
    return;
  }

  const iters = DATA.iterations || [];
  const state = {
    enabled: new Set(iters.map((it) => it.version_id)),
    xAxis: "step",
    smoothing: 0.25,
    sortKey: null,
    sortDir: "desc",
  };

  const ITER_CODE_SNIPPETS = {
    v0_baseline: {
      label: "V0 基线：直接复用 Part 1 Nature-CNN Actor-Critic",
      file: "advanced/networks.py",
      startLine: 13,
      endLine: 36,
      mappings: [
        { math: "Nature-CNN", note: "12×84×84 浅层 8×8/4 卷积" },
        { math: "Shared 512-D", note: "Actor 与 Critic 共享特征层" },
      ],
      code: `class NatureCNNActorCritic(nn.Module):
    """V0 Baseline: exact Part 1 Nature-DQN 3-layer CNN (12x84x84 -> 512-D)."""
    def __init__(self, in_channels=12, feature_dim=512, num_actions=2, init_flap_bias=-1.2):
        super().__init__()
        self.backbone = FlappyCNNBackbone(in_channels=in_channels, feature_dim=feature_dim)
        self.actor = orthogonal_init(nn.Linear(feature_dim, num_actions), gain=0.01)
        self.critic = orthogonal_init(nn.Linear(feature_dim, 1), gain=1.0)
        with torch.no_grad():
            self.actor.bias[0] = -init_flap_bias
            self.actor.bias[1] = init_flap_bias`,
    },
    v1_vision: {
      label: "V1 视觉升级：CoordConv (+XY 空间通道) + 3 阶段 IMPALA + 双塔解耦",
      file: "advanced/networks.py",
      startLine: 90,
      endLine: 117,
      mappings: [
        { math: "CoordConv", note: "L91–93 注入归一化 X/Y 坐标网格" },
        { math: "IMPALA ResNet", note: "L95–101 3×3 残差块保留小目标边缘" },
        { math: "LayerNorm", note: "L107 抗红/蓝/绿颜色分布偏移" },
      ],
      code: `# Precompute fixed normalized CoordConv (X, Y) meshgrid in [-1, 1]
ys = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, frame_size, 1).expand(1, 1, frame_size, frame_size)
xs = torch.linspace(-1.0, 1.0, frame_size).view(1, 1, 1, frame_size).expand(1, 1, frame_size, frame_size)
self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

self.stages = nn.Sequential(
    _ImpalaStage(in_channels + 2, 32),  # 96 -> 48
    _ImpalaStage(32, 64),               # 48 -> 24
    _ImpalaStage(64, 64),               # 24 -> 12 (9216-D)
    nn.ReLU(inplace=True),
    nn.Flatten(),
)
self.fc = nn.Sequential(
    orthogonal_init(nn.Linear(flat_dim, feature_dim)),
    nn.LayerNorm(feature_dim),
    nn.ReLU(inplace=True),
)`,
    },
    v2_curriculum: {
      label: "V2 课程学习：4 阶段紧凑 IMPALA + 3 阶段双通道退火 (45% → 25% → 10%)",
      file: "advanced/v2_curriculum/run.py",
      startLine: 23,
      endLine: 37,
      mappings: [
        { math: "impala_compact", note: "4 阶段下采样，参数 5.38M → 2.02M" },
        { math: "Curriculum", note: "L26–30 双通道 45% → 25% → 10%" },
        { math: "Banana=+2.0", note: "L35 与过管同等激励主动择道" },
      ],
      code: `arch="impala_compact",
frame_size=96,
total_steps=650_000,
curriculum=[
    (220_000, 0.45, 0.70),  # 阶段1：4.5倍高密度双通道避弹/吃蕉特训
    (420_000, 0.25, 0.65),  # 阶段2：平衡单双通道与红蓝变速切换
    (650_000, 0.10, 0.65),  # 阶段3：回归真实 10% 目标分布精调
],
lr=2.5e-4, lr_end=2.5e-5,
ent_coef=0.024, ent_coef_end=0.003,
banana_bonus_reward=2.0,`,
    },
    v3_ppo: {
      label: "V3-PPO 终版：热启动 V2 + 55% 红管高速特训 + 低熵紧缩 Clip=0.08",
      file: "advanced/v3_ppo/run.py",
      startLine: 25,
      endLine: 41,
      mappings: [
        { math: "55% Red Turbo", note: "L29 针对性攻克 1.4× 高速态失误" },
        { math: "Clip = 0.08", note: "L34 收紧信任域消除高速抖动" },
        { math: "Warm-Start", note: "L41 热加载 V2 100% 避弹表征" },
      ],
      code: `arch="impala_compact",
frame_size=96,
total_steps=350_000,
curriculum=[
    (150_000, 0.12, 0.65, (0.25, 0.55, 0.20)),  # 红柱占比拉升至 55%
    (350_000, 0.10, 0.65, (0.50, 0.25, 0.25)),  # 回归标准绿/红/蓝目标分布
],
lr=8.0e-5, lr_end=1.0e-5,
clip_coef=0.08,
ent_coef=0.005, ent_coef_end=0.0005,
init_checkpoint=v2_best,`,
    },
    v3_dqn: {
      label: "V3-D3QN 对照：同款 IMPALA 视觉骨干 + Double Dueling Q + 课程回放",
      file: "advanced/v3_dqn/run.py",
      startLine: 22,
      endLine: 39,
      mappings: [
        { math: "Off-Policy", note: "uint8 Replay Buffer (45k) + τ=0.008" },
        { math: "Curriculum", note: "L24–27 双通道 35% → 10% 两阶段" },
      ],
      code: `frame_size=96,
total_steps=180_000,
curriculum=[
    (90_000, 0.35, 0.65),
    (180_000, 0.10, 0.65),
],
num_envs=8,
buffer_size=45_000,
batch_size=96,
train_freq=8,
lr=2.0e-4, lr_end=3.0e-5,
tau=0.008, eps_decay_steps=80_000, eps_end=0.04,`,
    },
  };

  const fmtSteps = (n) => {
    if (n == null) return "—";
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + "M";
    if (n >= 1_000) return (n / 1_000).toFixed(0) + "k";
    return String(Math.round(n));
  };

  const fmtDur = (sec) => {
    if (sec == null) return "—";
    const s = Math.max(0, Math.round(sec));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${r}s`;
    return `${r}s`;
  };

  const ema = (vals, a) => {
    if (!a || vals.length <= 1) return vals.slice();
    const out = [vals[0]];
    for (let i = 1; i < vals.length; i++) out.push(a * out[i - 1] + (1 - a) * vals[i]);
    return out;
  };

  const paradigmBadge = (p) =>
    String(p).includes("Off-Policy")
      ? `<span class="badge badge-off">${p}</span>`
      : `<span class="badge badge-on">${p}</span>`;

  // -------- Hero & KPIs --------
  function renderHero() {
    const hw = DATA.hardware || {};
    const chips = [
      hw.cpu ? `Chip: ${hw.cpu}` : null,
      hw.device ? `Device: ${String(hw.device).toUpperCase()}` : null,
      "Dual-Channel: 10% (Bomb ≤1, Banana 1–2)",
      "Colors: 50% Green · 25% Red (1.4×) · 25% Blue (0.7×)",
    ].filter(Boolean);
    document.getElementById("adv-hardware-badges").innerHTML = chips
      .map((c) => `<span class="chip">${c}</span>`)
      .join("");
    document.getElementById("adv-generated-at").textContent = DATA.generated_at || "—";

    const sorted = [...iters].sort((a, b) => (b.final_eval?.mean_pipes || 0) - (a.final_eval?.mean_pipes || 0));
    const best = sorted[0];
    const v0 = iters.find((i) => i.version_id === "v0_baseline");
    const maxPipes = Math.max(0, ...iters.map((i) => i.final_eval?.max_pipes || 0));
    const bestBomb = Math.max(0, ...iters.map((i) => i.final_eval?.bomb_avoid_rate || 0));
    const bestBanana = Math.max(0, ...iters.map((i) => i.final_eval?.banana_collect_rate || 0));
    const gain =
      best && v0 && (v0.final_eval?.mean_pipes || 0) > 0
        ? `${((best.final_eval.mean_pipes / v0.final_eval.mean_pipes)).toFixed(1)}× vs V0`
        : "从零演进至 200+";

    const kpis = [
      {
        label: "最强进阶版本",
        value: best ? best.version_id.toUpperCase() : "—",
        sub: best ? `12局均分 ${best.final_eval.mean_pipes.toFixed(1)} 管 (${gain})` : "",
        color: best?.color || "#34d399",
      },
      {
        label: "最高单局过管数",
        value: `${maxPipes} Pipes`,
        sub: "全要素满配环境（目标 200 柱）",
        color: maxPipes >= 200 ? "#34d399" : "#fbbf24",
      },
      {
        label: "最高炸弹回避率",
        value: `${(bestBomb * 100).toFixed(1)}%`,
        sub: "三段式双通道危险识别与变道",
        color: "#38bdf8",
      },
      {
        label: "最高香蕉收集率",
        value: `${(bestBanana * 100).toFixed(1)}%`,
        sub: "安全前提下主动择道吃分",
        color: "#facc15",
      },
    ];
    document.getElementById("adv-kpi-grid").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value" style="color:${k.color}">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
      )
      .join("");

    if (DATA.assets?.mechanics_strip) {
      document.getElementById("img-mechanics-strip").src = DATA.assets.mechanics_strip;
    }
    if (DATA.assets?.vision_stack) {
      document.getElementById("img-adv-stack").src = DATA.assets.vision_stack;
    }
  }

  // -------- Iteration Timeline (Lab Journal) --------
  function renderDeathBar(ev) {
    const dc = ev.death_causes || {};
    const total = Math.max(1, ev.num_episodes || 12);
    const segments = [
      { key: "cleared_limit", label: "通关上限(250管)", color: "#34d399" },
      { key: "pipe", label: "撞柱子", color: "#38bdf8" },
      { key: "bomb", label: "撞炸弹", color: "#fb7185" },
      { key: "ground", label: "触地", color: "#f59e0b" },
    ];
    const barParts = segments
      .filter((s) => (dc[s.key] || 0) > 0)
      .map((s) => {
        const pct = ((dc[s.key] / total) * 100).toFixed(1);
        return `<div style="width:${pct}%;background:${s.color}" title="${s.label}: ${dc[s.key]}/${total} (${pct}%)"></div>`;
      })
      .join("");

    const legend = segments
      .filter((s) => (dc[s.key] || 0) > 0)
      .map(
        (s) =>
          `<span class="death-chip"><i style="background:${s.color}"></i>${s.label}: <strong>${dc[s.key]}/${total}</strong></span>`
      )
      .join("");

    const ds = ev.death_speeds || {};
    const speedNote = Object.keys(ds).length
      ? `<div class="death-speed-note">失误时速度态分布：常速 ${ds.normal || 0} · 红加速 ${ds.fast || 0} · 蓝减速 ${ds.slow || 0}</div>`
      : `<div class="death-speed-note" style="color:#34d399">全部评估局均无失误通关！</div>`;

    return `
      <div class="death-wrap">
        <div class="death-title">12 局评估结局 / 死因归因分布</div>
        <div class="death-stacked-bar">${barParts}</div>
        <div class="death-legend">${legend}</div>
        ${speedNote}
      </div>`;
  }

  function renderTimeline() {
    const wrap = document.getElementById("iteration-timeline");
    wrap.innerHTML = iters
      .map((it, idx) => {
        const ev = it.final_eval || {};
        const hit = Boolean(ev.target_200_achieved || (it.video?.pipes_recorded || 0) >= 200);
        const analysis = it.analysis || {};
        return `
        <article class="card timeline-card" style="border-left: 4px solid ${it.color}">
          <div class="timeline-head">
            <div>
              <div class="timeline-step-tag" style="color:${it.color}">ITERATION 0${idx} · ${it.version_id.toUpperCase()}</div>
              <h3>${it.title}</h3>
              <p class="timeline-sub">${it.subtitle || ""}</p>
            </div>
            <div class="timeline-badges">
              ${paradigmBadge(it.paradigm)}
              ${hit ? '<span class="badge badge-pass">✓ 达成 200+ 柱子</span>' : '<span class="badge badge-miss">未达 200 目标</span>'}
              <a class="inline-jump-link" href="#adv-video-card-${it.version_id}" data-jump-video="${it.version_id}">▶ 看本版视频</a>
              <a class="inline-jump-link" href="algorithms.html#${String(it.paradigm).includes("Off-Policy") ? "d3qn-card" : "ppo-card"}">📚 原理 & 源码 ↗</a>
            </div>
          </div>

          <div class="timeline-metrics">
            <div class="mini-stat"><span>12 局均过管</span><strong style="color:${it.color}">${(ev.mean_pipes ?? 0).toFixed(1)} ± ${(ev.std_pipes ?? 0).toFixed(1)}</strong></div>
            <div class="mini-stat"><span>最高过管</span><strong>${ev.max_pipes ?? 0} 管</strong></div>
            <div class="mini-stat"><span>200 管通关率</span><strong>${((ev.target_200_rate ?? 0) * 100).toFixed(0)}%</strong></div>
            <div class="mini-stat"><span>炸弹回避率</span><strong style="color:#38bdf8">${((ev.bomb_avoid_rate ?? 0) * 100).toFixed(1)}% (${ev.bombs_avoided ?? 0}/${ev.bombs_seen ?? 0})</strong></div>
            <div class="mini-stat"><span>香蕉收集率</span><strong style="color:#facc15">${((ev.banana_collect_rate ?? 0) * 100).toFixed(1)}% (均 +${(ev.mean_bananas ?? 0).toFixed(1)})</strong></div>
            <div class="mini-stat"><span>训练开销</span><strong>${fmtSteps(it.total_steps)} · ${fmtDur(it.train_time_sec)}</strong></div>
          </div>

          <div class="timeline-body">
            <div class="timeline-col">
              <h4>🎯 设计假设与本轮核心改动</h4>
              <p class="hypothesis-text">${it.hypothesis || ""}</p>
              <ul class="change-list">
                ${(it.changes || []).map((c) => `<li>${c}</li>`).join("")}
              </ul>
              <div class="arch-footnote">
                <code>${it.architecture?.backbone || ""}</code> · <code>${it.architecture?.head || ""}</code> ·
                <strong>${(it.architecture?.trainable_params || 0).toLocaleString()}</strong> params
              </div>
            </div>

            <div class="timeline-col">
              ${renderDeathBar(ev)}
              ${
                analysis.finding
                  ? `<div class="analysis-box">
                      <div><strong>🔍 实测问题诊断：</strong>${analysis.finding}</div>
                      ${analysis.next_step ? `<div style="margin-top:6px;color:#7dd3fc"><strong>➡ 下一轮演进决策：</strong>${analysis.next_step}</div>` : ""}
                    </div>`
                  : ""
              }
            </div>
          </div>
          <details class="code-drawer">
            <summary>💻 查看本轮核心代码改动快照（<code>${(ITER_CODE_SNIPPETS[it.version_id]?.file) || "advanced/"}</code>）</summary>
            <div class="code-drawer-body" id="iter-code-${it.version_id}"></div>
          </details>
        </article>`;
      })
      .join("");

    // Render authentic code snippets inside each iteration drawer
    if (window.FLAPPY_SHARED) {
      iters.forEach((it) => {
        const snip = ITER_CODE_SNIPPETS[it.version_id];
        const mount = document.getElementById(`iter-code-${it.version_id}`);
        if (snip && mount) window.FLAPPY_SHARED.renderCodeTabs(mount, [snip]);
      });
    }

    // Wire "Jump to version video" links so they also switch video tab back to grid if needed
    wrap.querySelectorAll("[data-jump-video]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        const vidId = link.dataset.jumpVideo;
        const gridBtn = document.querySelector('#adv-video-tabs .tab-btn[data-mode="grid"]');
        if (gridBtn && !gridBtn.classList.contains("active")) gridBtn.click();
        const card = document.getElementById(`adv-video-card-${vidId}`);
        if (card) {
          card.scrollIntoView({ behavior: "smooth", block: "center" });
          card.classList.remove("hash-highlight");
          void card.offsetWidth;
          card.classList.add("hash-highlight");
        }
      });
    });
  }

  // -------- SVG Chart Engine --------
  const tooltip = document.getElementById("chart-tooltip");

  function drawLineChart(containerId, seriesList, options = {}) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const width = Math.max(420, el.clientWidth || 560);
    const height = 300;
    const pad = { top: 20, right: 24, bottom: 38, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const active = seriesList.filter((s) => s.points.length > 0);
    if (!active.length) {
      el.innerHTML = `<div style="display:flex;height:100%;align-items:center;justify-content:center;color:#64748b;font-size:13px;">暂无数据</div>`;
      return;
    }

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    active.forEach((s) =>
      s.points.forEach((p) => {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
      })
    );
    if (options.minY != null) yMin = Math.min(options.minY, yMin);
    if (options.maxY != null) yMax = Math.max(options.maxY, yMax);
    if (options.targetY != null) yMax = Math.max(yMax, options.targetY * 1.08);
    if (xMax === xMin) xMax = xMin + 1;
    if (yMax === yMin) yMax = yMin + 1;
    const yPad = (yMax - yMin) * 0.06;
    yMax += yPad;
    if (options.minY == null) yMin -= yPad;

    const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    const fmtX = (v) => (state.xAxis === "wall_time" ? `${(v / 60).toFixed(1)}m` : fmtSteps(v));

    let grid = "";
    for (let i = 0; i <= 5; i++) {
      const v = yMin + ((yMax - yMin) * i) / 5;
      const y = sy(v);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#1e293b"/>`;
      const txt = options.isPercent ? `${Math.round(v)}%` : Math.abs(v) >= 50 ? Math.round(v) : v.toFixed(1);
      grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${txt}</text>`;
    }
    for (let i = 0; i <= 5; i++) {
      const v = xMin + ((xMax - xMin) * i) / 5;
      const x = sx(v);
      grid += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${height - pad.bottom}" stroke="#1e293b" stroke-dasharray="3,4"/>`;
      grid += `<text x="${x}" y="${height - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">${fmtX(v)}</text>`;
    }

    let target = "";
    if (options.targetY != null && options.targetY >= yMin && options.targetY <= yMax) {
      const ty = sy(options.targetY);
      target = `<line x1="${pad.left}" y1="${ty}" x2="${width - pad.right}" y2="${ty}" stroke="#34d399" stroke-width="1.5" stroke-dasharray="6,5"/>
        <text x="${width - pad.right - 4}" y="${ty - 6}" text-anchor="end" fill="#34d399" font-size="11" font-weight="700">Target: ${options.targetY} Pipes</text>`;
    }

    const paths = active
      .map((s) => {
        const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
        const dots = s.points
          .map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3" fill="${s.color}"/>`)
          .join("");
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.4" stroke-linejoin="round"/>${dots}`;
      })
      .join("");

    el.innerHTML = `<svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
      ${grid}${target}${paths}
      <line class="crosshair" x1="0" y1="${pad.top}" x2="0" y2="${height - pad.bottom}" stroke="#64748b" stroke-dasharray="3,3" visibility="hidden"/>
      <rect class="hit-area" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent"/>
    </svg>`;

    const svg = el.querySelector("svg");
    const hit = svg.querySelector(".hit-area");
    const ch = svg.querySelector(".crosshair");

    hit.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const rx = ((evt.clientX - rect.left) / rect.width) * width;
      const cx = Math.max(pad.left, Math.min(width - pad.right, rx));
      const xv = xMin + ((cx - pad.left) / plotW) * (xMax - xMin);
      ch.setAttribute("x1", cx);
      ch.setAttribute("x2", cx);
      ch.setAttribute("visibility", "visible");

      const rows = active
        .map((s) => {
          let best = s.points[0], md = Math.abs(best.x - xv);
          for (const p of s.points) {
            const d = Math.abs(p.x - xv);
            if (d < md) { md = d; best = p; }
          }
          const valStr = options.isPercent ? `${best.y.toFixed(1)}%` : best.y.toFixed(1);
          return `<div class="tooltip-row"><span><span class="algo-dot" style="background:${s.color}"></span>${s.name}</span><strong>${valStr}</strong></div>`;
        })
        .join("");

      tooltip.innerHTML = `<div class="tooltip-head">${state.xAxis === "wall_time" ? "Time" : "Step"}: ${fmtX(xv)}</div>${rows}`;
      tooltip.classList.remove("hidden");
      tooltip.style.left = Math.min(window.innerWidth - 230, evt.clientX + 14) + "px";
      tooltip.style.top = Math.max(12, evt.clientY - 24) + "px";
    });
    hit.addEventListener("mouseleave", () => {
      ch.setAttribute("visibility", "hidden");
      tooltip.classList.add("hidden");
    });
  }

  function renderCharts() {
    const activeIters = iters.filter((it) => state.enabled.has(it.version_id));
    const mk = (extractor, scale = 1) =>
      activeIters.map((it) => {
        const log = it.eval_log || [];
        const xs = [], ys = [];
        for (const r of log) {
          const v = extractor(r);
          const xv = state.xAxis === "wall_time" ? r.wall_time : r.step;
          if (v != null && xv != null && Number.isFinite(v)) {
            xs.push(xv);
            ys.push(v * scale);
          }
        }
        const sy = ema(ys, state.smoothing);
        return { name: it.version_id.toUpperCase(), color: it.color, points: xs.map((x, i) => ({ x, y: sy[i] })) };
      });

    drawLineChart("adv-chart-pipes", mk((r) => r.eval_mean_pipes), { minY: 0, targetY: 200 });
    drawLineChart("adv-chart-total", mk((r) => r.eval_mean_total), { minY: 0, targetY: 200 });
    drawLineChart("adv-chart-bomb", mk((r) => r.bomb_avoid_rate, 100), { minY: 0, maxY: 100, isPercent: true });
    drawLineChart("adv-chart-banana", mk((r) => r.banana_collect_rate, 100), { minY: 0, maxY: 100, isPercent: true });
  }

  function initControls() {
    const tEl = document.getElementById("adv-toggles");
    tEl.innerHTML = iters
      .map(
        (it) =>
          `<button class="algo-pill" data-id="${it.version_id}">
            <span class="algo-dot" style="background:${it.color};margin:0"></span>${it.version_id.toUpperCase()}
          </button>`
      )
      .join("");
    tEl.querySelectorAll(".algo-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.id;
        if (state.enabled.has(id)) {
          if (state.enabled.size === 1) return;
          state.enabled.delete(id);
          btn.classList.add("off");
        } else {
          state.enabled.add(id);
          btn.classList.remove("off");
        }
        renderCharts();
      });
    });

    document.querySelectorAll("#adv-xaxis-switch button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#adv-xaxis-switch button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.xAxis = btn.dataset.x;
        renderCharts();
      });
    });

    const slider = document.getElementById("adv-smooth-slider");
    const lbl = document.getElementById("adv-smooth-label");
    slider.addEventListener("input", () => {
      state.smoothing = parseFloat(slider.value);
      lbl.textContent = state.smoothing.toFixed(2);
      renderCharts();
    });
  }

  // -------- MP4 Video Theater (preload=none + poster + lazy compare) --------
  function renderVideos() {
    const grid = document.getElementById("adv-video-grid");
    grid.innerHTML = iters
      .map((it, idx) => {
        const v = it.video || {};
        const hit = (v.pipes_recorded || 0) >= 200;
        return `
        <div class="video-card" id="adv-video-card-${it.version_id}">
          <div class="video-card-head">
            <div><span class="algo-dot" style="background:${it.color}"></span><strong>${it.title}</strong></div>
            ${paradigmBadge(it.paradigm)}
          </div>
          ${
            it.web_video
              ? `<video id="adv-vid-${idx}" src="${it.web_video}" ${
                  it.web_poster ? `poster="${it.web_poster}"` : ""
                } controls muted loop playsinline preload="none"></video>`
              : `<div style="padding:40px;text-align:center;color:#94a3b8;">暂无录屏</div>`
          }
          <div class="video-card-foot">
            <div class="video-stats-row">
              <span>录屏：<strong style="color:${hit ? "#34d399" : "#fbbf24"}">${v.pipes_recorded ?? 0}/200 管</strong> · <strong style="color:#facc15">+${v.bananas_recorded ?? 0} 香蕉</strong></span>
              <span>${v.speedup ? `${v.speedup}x` : ""} · ${v.duration_sec ?? "—"}s · ${v.size_mb ?? "—"} MB</span>
            </div>
            <div class="video-stats-row">
              <span>播放器倍速：</span>
              <div class="speed-group" data-video="adv-vid-${idx}">
                <button class="speed-btn" data-rate="0.25">0.25x</button>
                <button class="speed-btn" data-rate="0.5">0.5x</button>
                <button class="speed-btn active" data-rate="1">1x</button>
                <button class="speed-btn" data-rate="2">2x</button>
              </div>
            </div>
          </div>
        </div>`;
      })
      .join("");

    grid.querySelectorAll(".speed-group").forEach((grp) => {
      const vid = document.getElementById(grp.dataset.video);
      grp.querySelectorAll(".speed-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          if (vid) vid.playbackRate = parseFloat(btn.dataset.rate);
          grp.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
        });
      });
    });

    const playable = iters.filter((i) => i.web_video);
    const lSel = document.getElementById("adv-cmp-left-sel");
    const rSel = document.getElementById("adv-cmp-right-sel");
    const lVid = document.getElementById("adv-cmp-left-vid");
    const rVid = document.getElementById("adv-cmp-right-vid");
    const opts = playable
      .map((i) => `<option value="${i.version_id}">${i.title} (${i.video?.pipes_recorded ?? 0}管 +${i.video?.bananas_recorded ?? 0}蕉)</option>`)
      .join("");
    lSel.innerHTML = opts;
    rSel.innerHTML = opts;
    if (playable.length >= 2) {
      lSel.value = playable[0].version_id;
      const bestFinal = playable.find((p) => p.version_id === "v3_ppo") || playable[playable.length - 1];
      rSel.value = bestFinal.version_id;
    }

    const updatePane = (sel, vidEl, metaId) => {
      const it = playable.find((i) => i.version_id === sel.value);
      if (!it) return;
      if (it.web_poster) vidEl.poster = it.web_poster;
      vidEl.preload = "none";
      vidEl.src = it.web_video;
      document.getElementById(metaId).innerHTML = `
        <span><span class="algo-dot" style="background:${it.color}"></span><strong>${it.title}</strong></span>
        <span style="color:#34d399;font-weight:700">${it.video?.pipes_recorded ?? 0}/200 管 · +${it.video?.bananas_recorded ?? 0} 蕉</span>`;
    };

    let cmpLoaded = false;
    const cmpBox = document.getElementById("adv-video-compare");
    document.querySelectorAll("#adv-video-tabs .tab-btn").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll("#adv-video-tabs .tab-btn").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const isCmp = tab.dataset.mode === "compare";
        grid.classList.toggle("hidden", isCmp);
        cmpBox.classList.toggle("hidden", !isCmp);
        if (isCmp && !cmpLoaded) {
          cmpLoaded = true;
          updatePane(lSel, lVid, "adv-cmp-left-meta");
          updatePane(rSel, rVid, "adv-cmp-right-meta");
        }
      });
    });

    lSel.addEventListener("change", () => updatePane(lSel, lVid, "adv-cmp-left-meta"));
    rSel.addEventListener("change", () => updatePane(rSel, rVid, "adv-cmp-right-meta"));
    document.getElementById("adv-sync-play").addEventListener("click", () => {
      if (lVid.paused || rVid.paused) { lVid.play().catch(() => {}); rVid.play().catch(() => {}); }
      else { lVid.pause(); rVid.pause(); }
    });
    document.getElementById("adv-sync-restart").addEventListener("click", () => {
      lVid.currentTime = 0; rVid.currentTime = 0;
      lVid.play().catch(() => {}); rVid.play().catch(() => {});
    });
    document.querySelectorAll("#adv-sync-speed .speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = parseFloat(btn.dataset.rate);
        lVid.playbackRate = r; rVid.playbackRate = r;
        document.querySelectorAll("#adv-sync-speed .speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });
  }

  // -------- Summary Table & Horizontal Bars (Section 1) --------
  function getSortedIters() {
    const list = [...iters];
    if (!state.sortKey) return list;
    const mul = state.sortDir === "asc" ? 1 : -1;
    const valOf = (it, key) => {
      const ev = it.final_eval || {};
      switch (key) {
        case "mean_pipes": return ev.mean_pipes ?? 0;
        case "max_pipes": return ev.max_pipes ?? 0;
        case "banana_rate": return ev.banana_collect_rate ?? 0;
        case "bomb_rate": return ev.bomb_avoid_rate ?? 0;
        case "total_score": return ev.mean_total_score ?? 0;
        case "train_time": return it.train_time_sec ?? 0;
        default: return 0;
      }
    };
    list.sort((a, b) => (valOf(a, state.sortKey) - valOf(b, state.sortKey)) * mul);
    return list;
  }

  function renderSummaryTable() {
    const tbody = document.querySelector("#adv-summary-table tbody");
    const rows = getSortedIters();
    tbody.innerHTML = rows
      .map((it) => {
        const ev = it.final_eval || {};
        const hit = Boolean(ev.target_200_achieved || (it.video?.pipes_recorded || 0) >= 200);
        const algoAnchor = String(it.paradigm).includes("Off-Policy") ? "d3qn-card" : "ppo-card";
        return `
        <tr>
          <td>
            <span class="algo-dot" style="background:${it.color}"></span><strong>${it.title}</strong>
            <a class="inline-jump-link" href="algorithms.html#${algoAnchor}">原理 ↗</a>
          </td>
          <td>${paradigmBadge(it.paradigm)}</td>
          <td><code>${(it.architecture?.input_shape || []).join("×")}</code><div style="font-size:11.5px;color:#94a3b8;margin-top:3px">${it.architecture?.backbone || ""}</div></td>
          <td><strong>${(ev.mean_pipes ?? 0).toFixed(1)}</strong> <span style="color:#94a3b8">± ${(ev.std_pipes ?? 0).toFixed(1)}</span></td>
          <td><strong>${ev.max_pipes ?? 0}</strong></td>
          <td>${hit ? '<span class="badge badge-pass">✓ 达成 200+</span>' : '<span class="badge badge-miss">未达 200</span>'}</td>
          <td>+${(ev.mean_bananas ?? 0).toFixed(1)} <span style="color:#facc15">(${((ev.banana_collect_rate ?? 0) * 100).toFixed(0)}%)</span></td>
          <td><strong style="color:#38bdf8">${((ev.bomb_avoid_rate ?? 0) * 100).toFixed(1)}%</strong></td>
          <td><strong>${(ev.mean_total_score ?? 0).toFixed(1)}</strong></td>
          <td>${fmtSteps(it.total_steps)} · ${fmtDur(it.train_time_sec)}</td>
        </tr>`;
      })
      .join("");

    // Horizontal progress bars matching Part 1 visual rhythm
    const barsEl = document.getElementById("adv-leaderboard-bars");
    if (barsEl) {
      const maxVal = Math.max(100, ...iters.map((it) => it.final_eval?.mean_total_score || 0));
      barsEl.innerHTML = rows
        .map((it) => {
          const ev = it.final_eval || {};
          const score = ev.mean_total_score || 0;
          const pct = Math.max(2, (score / maxVal) * 100);
          return `
            <div class="bar-row" style="grid-template-columns: 210px 1fr 145px;">
              <div class="bar-label"><span class="algo-dot" style="background:${it.color}"></span>${it.version_id.toUpperCase()} (${it.paradigm.split(" ")[0]})</div>
              <div class="bar-track">
                <div class="bar-fill" style="width:${pct}%;background:linear-gradient(90deg, ${it.color}cc, ${it.color});"></div>
              </div>
              <div class="bar-num">${score.toFixed(1)} 分 (最高 ${ev.max_pipes ?? 0} 管)</div>
            </div>`;
        })
        .join("");
    }
  }

  function initSummarySorting() {
    if (!window.FLAPPY_SHARED) return;
    window.FLAPPY_SHARED.enhanceSortableTable(
      document.getElementById("adv-summary-table"),
      [
        { sortable: false },
        { sortable: false },
        { sortable: false },
        { sortable: true, key: "mean_pipes", defaultDir: "desc" },
        { sortable: true, key: "max_pipes", defaultDir: "desc" },
        { sortable: false },
        { sortable: true, key: "banana_rate", defaultDir: "desc" },
        { sortable: true, key: "bomb_rate", defaultDir: "desc" },
        { sortable: true, key: "total_score", defaultDir: "desc" },
        { sortable: true, key: "train_time", defaultDir: "asc" },
      ],
      (key, dir) => {
        state.sortKey = key;
        state.sortDir = dir;
        renderSummaryTable();
      }
    );
  }

  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll("#sidebar-toc .sidebar-link"));
    if (!links.length) return;
    const sections = links
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    const onScroll = () => {
      let currentId = sections[0]?.id;
      const offset = window.scrollY + 140;
      for (const sec of sections) {
        if (sec.offsetTop <= offset) currentId = sec.id;
      }
      links.forEach((a) => {
        a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  renderHero();
  renderSummaryTable();
  initSummarySorting();
  renderVideos();
  initControls();
  renderCharts();
  renderTimeline();
  initScrollSpy();
  if (window.FLAPPY_SHARED) {
    window.FLAPPY_SHARED.mountGiscusComments("giscus-comments", "Part 2 · Flappy Bird Pro 进阶架构演进录");
  }
  window.addEventListener("resize", () => renderCharts());
})();
