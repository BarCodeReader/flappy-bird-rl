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
    smoothing: 0.25,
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
        </article>`;
      })
      .join("");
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
      grid += `<text x="${x}" y="${height - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">${fmtSteps(v)}</text>`;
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

      tooltip.innerHTML = `<div class="tooltip-head">Step: ${fmtSteps(xv)}</div>${rows}`;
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
          if (v != null && Number.isFinite(v)) {
            xs.push(r.step);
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
        <div class="video-card">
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
  function renderSummaryTable() {
    const tbody = document.querySelector("#adv-summary-table tbody");
    tbody.innerHTML = iters
      .map((it) => {
        const ev = it.final_eval || {};
        const hit = Boolean(ev.target_200_achieved || (it.video?.pipes_recorded || 0) >= 200);
        return `
        <tr>
          <td><span class="algo-dot" style="background:${it.color}"></span><strong>${it.title}</strong></td>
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
      barsEl.innerHTML = iters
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
  renderVideos();
  initControls();
  renderCharts();
  renderTimeline();
  initScrollSpy();
  window.addEventListener("resize", () => renderCharts());
})();
