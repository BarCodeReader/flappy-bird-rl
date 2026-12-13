/* Flappy Bird CNN Deep RL Benchmark Interactive Dashboard (Zero-Dependency SVG Charts) */

(function () {
  const DATA = window.FLAPPY_BENCHMARK_DATA;
  if (!DATA) {
    document.body.innerHTML =
      '<div style="padding:40px;color:#f8fafc;font-family:sans-serif;">未找到 report_data.js，请先运行 <code>python -m scripts.build_report</code>。</div>';
    return;
  }

  const state = {
    enabledAlgos: new Set(DATA.algorithms.map((a) => a.algo)),
    xAxis: "step", // "step" | "wall_time"
    smoothing: 0.35,
    activeConfigAlgo: DATA.algorithms[0]?.algo || null,
    sortKey: "mean_score",
    sortDir: "desc",
  };

  const fmtSteps = (n) => {
    if (n == null) return "—";
    if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + "M";
    if (n >= 1_000) return (n / 1_000).toFixed(1) + "k";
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

  const ema = (values, alpha) => {
    if (!alpha || alpha <= 0 || values.length <= 1) return values.slice();
    const out = [values[0]];
    for (let i = 1; i < values.length; i++) {
      out.push(alpha * out[i - 1] + (1 - alpha) * values[i]);
    }
    return out;
  };

  const badgeCategory = (cat) => {
    if (cat === "Off-Policy") return '<span class="badge badge-off">Off-Policy</span>';
    if (cat === "On-Policy") return '<span class="badge badge-on">On-Policy</span>';
    return '<span class="badge badge-base">Baseline</span>';
  };

  // ---------------- Hero & KPIs ----------------
  function renderHero() {
    const hw = DATA.hardware || {};
    const badges = [
      hw.cpu ? `Chip: ${hw.cpu}` : null,
      hw.ram_gb ? `RAM: ${hw.ram_gb} GB` : null,
      hw.device ? `Accelerator: ${String(hw.device).toUpperCase()}` : null,
      hw.torch ? `PyTorch ${hw.torch}` : null,
      "Input: 12×84×84 (4×RGB) → 512-D CNN",
    ].filter(Boolean);
    document.getElementById("hardware-badges").innerHTML = badges
      .map((b) => `<span class="chip">${b}</span>`)
      .join("");
    document.getElementById("generated-at").textContent = DATA.generated_at || "—";

    const algos = DATA.algorithms;
    const sorted = [...algos].sort(
      (a, b) => (b.final_eval?.mean_score || 0) - (a.final_eval?.mean_score || 0)
    );
    const bestAlgo = sorted[0];
    const maxSingle = Math.max(0, ...algos.map((a) => a.final_eval?.max_score || 0));
    const hit200Count = algos.filter(
      (a) => a.final_eval?.target_200_achieved || (a.video?.pipes_recorded || 0) >= 200
    ).length;
    const totalSteps = algos.reduce((s, a) => s + (a.total_steps || 0), 0);
    const totalTime = algos.reduce((s, a) => s + (a.train_time_sec || 0), 0);

    const kpis = [
      {
        label: "最佳算法（评估均分）",
        value: bestAlgo ? bestAlgo.display_name : "—",
        sub: bestAlgo
          ? `10局均分 ${(bestAlgo.final_eval?.mean_score || 0).toFixed(1)} 管 (${bestAlgo.category})`
          : "",
        color: bestAlgo?.color || "#38bdf8",
      },
      {
        label: "最高单局过管数",
        value: `${maxSingle} Pipes`,
        sub: `目标线：${DATA.target_pipes} 管道`,
        color: maxSingle >= 200 ? "#34d399" : "#fbbf24",
      },
      {
        label: "达成 200+ 管道算法",
        value: `${hit200Count} / ${algos.length}`,
        sub: "基于纯 12×84×84 RGB 像素视觉控制",
        color: "#38bdf8",
      },
      {
        label: "累计视觉训练步数",
        value: fmtSteps(totalSteps),
        sub: `总训练耗时 ${fmtDur(totalTime)} (约 ${fmtSteps(totalSteps * 2)} 游戏帧)`,
        color: "#a78bfa",
      },
    ];

    document.getElementById("kpi-grid").innerHTML = kpis
      .map(
        (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-value" style="color:${k.color}">${k.value}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>`
      )
      .join("");
  }

  // ---------------- Leaderboard ----------------
  function getSortedAlgos() {
    const list = [...DATA.algorithms];
    const mul = state.sortDir === "asc" ? 1 : -1;
    const valOf = (a, key) => {
      switch (key) {
        case "mean_score": return a.final_eval?.mean_score ?? -1;
        case "max_score": return a.final_eval?.max_score ?? -1;
        case "video_pipes": return a.video?.pipes_recorded ?? -1;
        case "train_time": return a.train_time_sec ?? Number.MAX_SAFE_INTEGER;
        case "ms50": return a.milestones?.["50"]?.step ?? Number.MAX_SAFE_INTEGER;
        default: return a.final_eval?.mean_score ?? -1;
      }
    };
    list.sort((a, b) => (valOf(a, state.sortKey) - valOf(b, state.sortKey)) * mul);
    return list;
  }

  function renderLeaderboard() {
    const rows = getSortedAlgos();
    const tbody = document.querySelector("#leaderboard-table tbody");

    const makeRow = (item, rankText) => {
      const ev = item.final_eval || {};
      const vid = item.video || {};
      const hit200 = Boolean(ev.target_200_achieved || (vid.pipes_recorded || 0) >= 200);
      const ms50 = item.milestones?.["50"]?.step;
      const ms200 = item.milestones?.["200"]?.step;
      const color = item.color || "#94a3b8";
      const theoryLink =
        item.category === "Baseline"
          ? ""
          : `<a class="inline-jump-link" href="algorithms.html#${item.algo}-card">原理 & 源码 ↗</a>`;

      return `
        <tr>
          <td><strong>${rankText}</strong></td>
          <td><span class="algo-dot" style="background:${color}"></span><strong>${item.display_name}</strong>${theoryLink}</td>
          <td>${badgeCategory(item.category)}</td>
          <td><strong>${(ev.mean_score ?? 0).toFixed(1)}</strong> <span style="color:#94a3b8">± ${(ev.std_score ?? 0).toFixed(1)}</span></td>
          <td><strong>${ev.max_score ?? 0}</strong></td>
          <td>${
            item.category === "Baseline"
              ? '<span class="badge badge-base">参照基线</span>'
              : hit200
              ? '<span class="badge badge-pass">✓ 达成 200+</span>'
              : '<span class="badge badge-miss">未达 200</span>'
          }</td>
          <td>${vid.pipes_recorded != null ? `${vid.pipes_recorded} / ${vid.target_pipes || 200}` : "—"}</td>
          <td>${item.total_steps ? `${fmtSteps(item.total_steps)} · ${fmtDur(item.train_time_sec)}` : "未训练"}</td>
          <td>${ms50 ? fmtSteps(ms50) : "—"} / ${ms200 ? fmtSteps(ms200) : "—"}</td>
        </tr>`;
    };

    const allHtml = rows.map((r, i) => makeRow(r, `#${i + 1}`));
    if (DATA.random_baseline) {
      allHtml.push(makeRow({ ...DATA.random_baseline, color: "#94a3b8" }, "—"));
    }
    tbody.innerHTML = allHtml.join("");

    // Horizontal bars
    const maxBar = Math.max(
      250,
      ...rows.map((r) => r.final_eval?.mean_score || 0)
    );
    const targetPct = Math.min(100, (200 / maxBar) * 100);
    const barItems = [...rows];
    if (DATA.random_baseline) {
      barItems.push({ ...DATA.random_baseline, color: "#64748b" });
    }
    document.getElementById("leaderboard-bars").innerHTML = barItems
      .map((item) => {
        const val = item.final_eval?.mean_score || 0;
        const pct = Math.max(1, (val / maxBar) * 100);
        return `
          <div class="bar-row">
            <div class="bar-label"><span class="algo-dot" style="background:${item.color}"></span>${item.display_name}</div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%;background:linear-gradient(90deg, ${item.color}cc, ${item.color});"></div>
              <div class="bar-target-line" style="left:${targetPct}%" title="200 Pipes Target"></div>
            </div>
            <div class="bar-num">${val.toFixed(1)} 管</div>
          </div>`;
      })
      .join("");
  }

  function initLeaderboardSorting() {
    if (!window.FLAPPY_SHARED) return;
    window.FLAPPY_SHARED.enhanceSortableTable(
      document.getElementById("leaderboard-table"),
      [
        { sortable: false },
        { sortable: false },
        { sortable: false },
        { sortable: true, key: "mean_score", defaultDir: "desc" },
        { sortable: true, key: "max_score", defaultDir: "desc" },
        { sortable: false },
        { sortable: true, key: "video_pipes", defaultDir: "desc" },
        { sortable: true, key: "train_time", defaultDir: "asc" },
        { sortable: true, key: "ms50", defaultDir: "asc" },
      ],
      (key, dir) => {
        state.sortKey = key;
        state.sortDir = dir;
        renderLeaderboard();
      }
    );
  }

  // ---------------- Video Theater ----------------
  function renderVideos() {
    const grid = document.getElementById("video-grid-view");
    const items = [...DATA.algorithms];
    if (DATA.random_baseline) {
      items.push({ ...DATA.random_baseline, color: "#94a3b8" });
    }

    grid.innerHTML = items
      .map((item, idx) => {
        const v = item.video || {};
        const src = item.web_video || "";
        const hit = (v.pipes_recorded || 0) >= 200;
        return `
        <div class="video-card">
          <div class="video-card-head">
            <div>
              <span class="algo-dot" style="background:${item.color}"></span>
              <strong>${item.display_name}</strong>
            </div>
            ${badgeCategory(item.category)}
          </div>
          ${
            src
              ? `<video id="grid-video-${idx}" src="${src}" ${
                  item.web_poster ? `poster="${item.web_poster}"` : ""
                } controls muted loop playsinline preload="none"></video>`
              : `<div style="padding:40px;text-align:center;color:#94a3b8;">暂无录制视频</div>`
          }
          <div class="video-card-foot">
            <div class="video-stats-row">
              <span>录屏得分：<strong style="color:${hit ? "#34d399" : "#fbbf24"}">${v.pipes_recorded ?? 0} / ${v.target_pipes ?? 200} Pipes</strong></span>
              <span>${v.speedup ? `${v.speedup}x 加速` : ""} · ${v.duration_sec ?? "—"}s · ${v.size_mb ?? "—"} MB</span>
            </div>
            <div class="video-stats-row">
              <span>播放器倍速：</span>
              <div class="speed-group" data-video="grid-video-${idx}">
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

    // Per-card speed controls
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

    // Mode tabs (lazy-load compare videos only when Compare tab is opened)
    let compareLoaded = false;
    const tabs = document.querySelectorAll("#video-mode-tabs .tab-btn");
    const compareView = document.getElementById("video-compare-view");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        tabs.forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const isCompare = tab.dataset.mode === "compare";
        grid.classList.toggle("hidden", isCompare);
        compareView.classList.toggle("hidden", !isCompare);
        if (isCompare && !compareLoaded) {
          compareLoaded = true;
          updateComparePane(leftSel, leftVid, "compare-left-meta");
          updateComparePane(rightSel, rightVid, "compare-right-meta");
        }
      });
    });

    // Compare dropdowns
    const leftSel = document.getElementById("compare-left-select");
    const rightSel = document.getElementById("compare-right-select");
    const leftVid = document.getElementById("compare-left-video");
    const rightVid = document.getElementById("compare-right-video");

    const playable = items.filter((i) => i.web_video);
    const optHtml = playable
      .map((i) => `<option value="${i.algo}">${i.display_name} (${i.video?.pipes_recorded ?? 0} Pipes)</option>`)
      .join("");
    leftSel.innerHTML = optHtml;
    rightSel.innerHTML = optHtml;

    const offDefault = playable.find((i) => i.category === "Off-Policy")?.algo || playable[0]?.algo;
    const onDefault = playable.find((i) => i.category === "On-Policy")?.algo || playable[1]?.algo || playable[0]?.algo;
    if (offDefault) leftSel.value = offDefault;
    if (onDefault) rightSel.value = onDefault;

    const updateComparePane = (sel, vidEl, metaId) => {
      const item = playable.find((i) => i.algo === sel.value);
      if (!item) return;
      if (item.web_poster) vidEl.poster = item.web_poster;
      vidEl.preload = "metadata";
      vidEl.src = item.web_video;
      document.getElementById(metaId).innerHTML = `
        <span><span class="algo-dot" style="background:${item.color}"></span><strong>${item.display_name}</strong> ${badgeCategory(item.category)}</span>
        <span style="color:#34d399;font-weight:700">${item.video?.pipes_recorded ?? 0} / 200 Pipes</span>`;
    };

    leftSel.addEventListener("change", () => updateComparePane(leftSel, leftVid, "compare-left-meta"));
    rightSel.addEventListener("change", () => updateComparePane(rightSel, rightVid, "compare-right-meta"));

    document.getElementById("sync-play-btn").addEventListener("click", () => {
      if (leftVid.paused || rightVid.paused) {
        leftVid.play().catch(() => {});
        rightVid.play().catch(() => {});
      } else {
        leftVid.pause();
        rightVid.pause();
      }
    });
    document.getElementById("sync-restart-btn").addEventListener("click", () => {
      leftVid.currentTime = 0;
      rightVid.currentTime = 0;
      leftVid.play().catch(() => {});
      rightVid.play().catch(() => {});
    });
    document.querySelectorAll("#sync-speed-group .speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = parseFloat(btn.dataset.rate);
        leftVid.playbackRate = r;
        rightVid.playbackRate = r;
        document.querySelectorAll("#sync-speed-group .speed-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });
  }

  // ---------------- SVG Line Chart Engine ----------------
  const tooltip = document.getElementById("chart-tooltip");

  function drawLineChart(containerId, seriesList, options = {}) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const width = Math.max(420, el.clientWidth || 560);
    const height = 310;
    const pad = { top: 20, right: 24, bottom: 38, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const active = seriesList.filter((s) => s.points.length > 0);
    if (active.length === 0) {
      el.innerHTML = `<div style="display:flex;height:100%;align-items:center;justify-content:center;color:#64748b;font-size:13px;">暂无可显示数据</div>`;
      return;
    }

    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    active.forEach((s) => {
      s.points.forEach((p) => {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
      });
    });
    if (options.includeZeroY) yMin = Math.min(0, yMin);
    if (options.targetLineY != null) yMax = Math.max(yMax, options.targetLineY * 1.08);
    if (xMax === xMin) xMax = xMin + 1;
    if (yMax === yMin) yMax = yMin + 1;
    const yPad = (yMax - yMin) * 0.08;
    yMax += yPad;
    if (!options.includeZeroY) yMin -= yPad;

    const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    let gridSvg = "";
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + ((yMax - yMin) * i) / yTicks;
      const y = sy(val);
      gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
      gridSvg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${
        Math.abs(val) >= 100 ? Math.round(val) : val.toFixed(1)
      }</text>`;
    }

    const xTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + ((xMax - xMin) * i) / xTicks;
      const x = sx(val);
      gridSvg += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${height - pad.bottom}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,4"/>`;
      const lbl = state.xAxis === "wall_time" ? `${(val / 60).toFixed(1)}m` : fmtSteps(val);
      gridSvg += `<text x="${x}" y="${height - 14}" text-anchor="middle" fill="#94a3b8" font-size="11">${lbl}</text>`;
    }

    let targetSvg = "";
    if (options.targetLineY != null && options.targetLineY >= yMin && options.targetLineY <= yMax) {
      const ty = sy(options.targetLineY);
      targetSvg = `
        <line x1="${pad.left}" y1="${ty}" x2="${width - pad.right}" y2="${ty}" stroke="#34d399" stroke-width="1.5" stroke-dasharray="6,5"/>
        <text x="${width - pad.right - 4}" y="${ty - 6}" text-anchor="end" fill="#34d399" font-size="11" font-weight="700">Target: ${options.targetLineY} Pipes</text>`;
    }

    const pathsSvg = active
      .map((s) => {
        const d = s.points
          .map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
          .join(" ");
        const dots =
          s.points.length <= 45
            ? s.points
                .map(
                  (p) =>
                    `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.7" fill="${s.color}" opacity="0.9"/>`
                )
                .join("")
            : "";
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/>${dots}`;
      })
      .join("");

    el.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
        ${gridSvg}
        ${targetSvg}
        ${pathsSvg}
        <line class="crosshair" x1="0" y1="${pad.top}" x2="0" y2="${height - pad.bottom}" stroke="#64748b" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>
        <rect class="hit-area" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent"/>
      </svg>`;

    const svg = el.querySelector("svg");
    const hit = svg.querySelector(".hit-area");
    const crosshair = svg.querySelector(".crosshair");

    hit.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / rect.width) * width;
      const clampedX = Math.max(pad.left, Math.min(width - pad.right, relX));
      const xVal = xMin + ((clampedX - pad.left) / plotW) * (xMax - xMin);

      crosshair.setAttribute("x1", clampedX);
      crosshair.setAttribute("x2", clampedX);
      crosshair.setAttribute("visibility", "visible");

      const header =
        state.xAxis === "wall_time"
          ? `Time: ${(xVal / 60).toFixed(1)} min`
          : `Step: ${fmtSteps(xVal)}`;

      const rowsHtml = active
        .map((s) => {
          let closest = s.points[0];
          let minD = Math.abs(closest.x - xVal);
          for (const p of s.points) {
            const d = Math.abs(p.x - xVal);
            if (d < minD) {
              minD = d;
              closest = p;
            }
          }
          return `<div class="tooltip-row">
            <span><span class="algo-dot" style="background:${s.color}"></span>${s.name}</span>
            <strong>${closest.y.toFixed(2)}</strong>
          </div>`;
        })
        .join("");

      tooltip.innerHTML = `<div class="tooltip-head">${header}</div>${rowsHtml}`;
      tooltip.classList.remove("hidden");
      tooltip.style.left = Math.min(window.innerWidth - 230, evt.clientX + 14) + "px";
      tooltip.style.top = Math.max(12, evt.clientY - 24) + "px";
    });

    hit.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      tooltip.classList.add("hidden");
    });
  }

  function drawMilestoneChart() {
    const el = document.getElementById("chart-milestones");
    const algos = DATA.algorithms.filter((a) => state.enabledAlgos.has(a.algo));
    const milestones = ["10", "50", "100", "200"];
    const width = Math.max(420, el.clientWidth || 560);
    const height = 310;
    const pad = { top: 24, right: 20, bottom: 44, left: 58 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    let maxVal = 10000;
    algos.forEach((a) => {
      milestones.forEach((m) => {
        const s = a.milestones?.[m]?.step;
        if (s && s > maxVal) maxVal = s;
      });
    });
    maxVal *= 1.15;

    const groupW = plotW / milestones.length;
    const barW = Math.min(24, (groupW - 22) / Math.max(1, algos.length));
    let svg = "";

    for (let i = 0; i <= 4; i++) {
      const val = (maxVal * i) / 4;
      const y = pad.top + plotH - (val / maxVal) * plotH;
      svg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#1e293b"/>`;
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="11">${fmtSteps(val)}</text>`;
    }

    milestones.forEach((m, gIdx) => {
      const gx = pad.left + gIdx * groupW + groupW / 2;
      svg += `<text x="${gx}" y="${height - 16}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-weight="700">${m} Pipes</text>`;
      const totalW = algos.length * (barW + 4);
      algos.forEach((a, aIdx) => {
        const step = a.milestones?.[m]?.step;
        const bx = gx - totalW / 2 + aIdx * (barW + 4);
        if (step) {
          const bh = Math.max(4, (step / maxVal) * plotH);
          const by = pad.top + plotH - bh;
          svg += `<rect x="${bx}" y="${by}" width="${barW}" height="${bh}" rx="4" fill="${a.color}">
            <title>${a.display_name}: ${fmtSteps(step)} steps to ${m} pipes</title>
          </rect>`;
        } else {
          svg += `<rect x="${bx}" y="${pad.top + plotH - 4}" width="${barW}" height="4" rx="2" fill="#334155" opacity="0.5">
            <title>${a.display_name}: 未达成 ${m} 管道</title>
          </rect>`;
        }
      });
    });

    el.innerHTML = `<svg viewBox="0 0 ${width} ${height}">${svg}</svg>`;
  }

  function renderAllCharts() {
    const enabled = DATA.algorithms.filter((a) => state.enabledAlgos.has(a.algo));
    const xKey = state.xAxis;

    const buildSeries = (algos, logField, valueExtractor, applySmooth = true) =>
      algos.map((a) => {
        const log = a[logField] || [];
        const xs = [];
        const ys = [];
        for (const row of log) {
          const v = valueExtractor(row);
          if (v != null && Number.isFinite(v)) {
            xs.push(row[xKey] ?? row.step ?? 0);
            ys.push(v);
          }
        }
        const sy = applySmooth ? ema(ys, state.smoothing) : ys;
        return {
          name: a.display_name,
          color: a.color,
          points: xs.map((x, i) => ({ x, y: sy[i] })),
        };
      });

    drawLineChart(
      "chart-eval-score",
      buildSeries(enabled, "eval_log", (r) => r.eval_mean_score, false),
      { includeZeroY: true, targetLineY: 200 }
    );
    drawLineChart(
      "chart-train-score",
      buildSeries(enabled, "train_log", (r) => r.mean_score_20, true),
      { includeZeroY: true, targetLineY: 200 }
    );
    drawLineChart(
      "chart-train-reward",
      buildSeries(enabled, "train_log", (r) => r.mean_reward_20, true),
      { includeZeroY: false }
    );
    drawLineChart(
      "chart-offpolicy-q",
      buildSeries(
        enabled.filter((a) => a.category === "Off-Policy"),
        "train_log",
        (r) => r.metrics?.mean_q,
        true
      ),
      { includeZeroY: false }
    );
    drawLineChart(
      "chart-onpolicy-ent",
      buildSeries(
        enabled.filter((a) => a.category === "On-Policy"),
        "train_log",
        (r) => r.metrics?.entropy,
        true
      ),
      { includeZeroY: true }
    );
    drawMilestoneChart();
  }

  function initChartControls() {
    const toggles = document.getElementById("algo-toggles");
    toggles.innerHTML = DATA.algorithms
      .map(
        (a) =>
          `<button class="algo-pill" data-algo="${a.algo}">
            <span class="algo-dot" style="background:${a.color};margin:0"></span>${a.display_name}
          </button>`
      )
      .join("");

    toggles.querySelectorAll(".algo-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const algo = btn.dataset.algo;
        if (state.enabledAlgos.has(algo)) {
          if (state.enabledAlgos.size === 1) return;
          state.enabledAlgos.delete(algo);
          btn.classList.add("off");
        } else {
          state.enabledAlgos.add(algo);
          btn.classList.remove("off");
        }
        renderAllCharts();
      });
    });

    document.querySelectorAll("#xaxis-switch button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#xaxis-switch button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.xAxis = btn.dataset.x;
        renderAllCharts();
      });
    });

    const slider = document.getElementById("smooth-slider");
    const smoothLabel = document.getElementById("smooth-label");
    slider.addEventListener("input", () => {
      state.smoothing = parseFloat(slider.value);
      smoothLabel.textContent = state.smoothing.toFixed(2);
      renderAllCharts();
    });
  }

  // ---------------- Vision & Taxonomy ----------------
  function renderVisionAndTaxonomy() {
    if (DATA.vision_assets) {
      document.getElementById("img-vision-raw").src = DATA.vision_assets.raw_frame;
      document.getElementById("img-vision-stack").src = DATA.vision_assets.stack_frames;
    }

    const tbody = document.querySelector("#taxonomy-table tbody");
    tbody.innerHTML = DATA.algorithms
      .map((a) => {
        const t = a.taxonomy || {};
        return `
        <tr>
          <td><span class="algo-dot" style="background:${a.color}"></span><strong>${a.display_name}</strong></td>
          <td>${badgeCategory(a.category)}<div style="font-size:11.5px;color:#94a3b8;margin-top:4px">${t.family || ""}</div></td>
          <td><code>${t.update_rule || "—"}</code></td>
          <td>${t.sample_reuse || "—"}</td>
          <td><code>${t.head_summary || a.architecture?.head || "—"}</code><div style="font-size:11.5px;color:#94a3b8;margin-top:3px">${(a.architecture?.trainable_params || 0).toLocaleString()} params</div></td>
          <td>
            <div style="color:#6ee7b7">✓ ${t.strengths || ""}</div>
            <div style="color:#fda4af;margin-top:4px">△ ${t.limitations || ""}</div>
          </td>
        </tr>`;
      })
      .join("");
  }

  // ---------------- Configs & Repro ----------------
  function renderConfigs() {
    const tabsEl = document.getElementById("config-tabs");
    const contentEl = document.getElementById("config-content");
    const cliEl = document.getElementById("cli-commands");
    const copyBtn = document.getElementById("cli-copy-btn");
    const srcLink = document.getElementById("cli-source-link");
    const theoryLink = document.getElementById("cli-theory-link");
    const cliLabel = document.getElementById("cli-toolbar-label");
    let currentCliText = "";

    const drawTab = (algoKey) => {
      state.activeConfigAlgo = algoKey;
      tabsEl.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.algo === algoKey);
      });
      const item = DATA.algorithms.find((a) => a.algo === algoKey);
      if (!item) return;

      const cfg = item.config || {};
      const entries = Object.entries(cfg).filter(([k]) => !["description", "algo", "display_name"].includes(k));
      contentEl.innerHTML = entries
        .map(
          ([k, v]) => `
        <div class="kv-item">
          <div class="kv-k">${k}</div>
          <div class="kv-v">${v}</div>
        </div>`
        )
        .join("");

      currentCliText = [
        "# 1. 激活 Conda 环境",
        "conda activate flappy-rl",
        "",
        `# 2. 重新训练 ${item.display_name}`,
        `python -m ${item.algo}.train`,
        "",
        `# 3. 确定性评估并导出 200 管道 MP4 录屏`,
        `python -m ${item.algo}.eval --episodes 10 --target-pipes 200 --record`,
        "",
        `# 4. 弹出原生 Pygame 窗口实时观战`,
        `python -m scripts.watch --algo ${item.algo} --render`,
      ].join("\n");

      cliEl.textContent = currentCliText;
      if (cliLabel) cliLabel.textContent = `${item.display_name} · 一键复现命令（Bash）`;
      if (srcLink && window.FLAPPY_SHARED) {
        srcLink.href = window.FLAPPY_SHARED.githubBlobUrl(`${item.algo}/agent.py`);
        srcLink.textContent = `${item.algo}/agent.py 源码 ↗`;
      }
      if (theoryLink) {
        theoryLink.href = `algorithms.html#${item.algo}-card`;
      }
    };

    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        if (window.FLAPPY_SHARED) window.FLAPPY_SHARED.copyText(currentCliText, copyBtn);
      });
    }

    tabsEl.innerHTML = DATA.algorithms
      .map(
        (a) =>
          `<button class="tab-btn" data-algo="${a.algo}"><span class="algo-dot" style="background:${a.color}"></span>${a.display_name}</button>`
      )
      .join("");

    tabsEl.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => drawTab(btn.dataset.algo));
    });

    if (state.activeConfigAlgo) drawTab(state.activeConfigAlgo);
  }

  // ScrollSpy for left sidebar TOC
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

  // Boot
  renderHero();
  renderLeaderboard();
  initLeaderboardSorting();
  renderVideos();
  initChartControls();
  renderAllCharts();
  renderVisionAndTaxonomy();
  renderConfigs();
  initScrollSpy();
  if (window.FLAPPY_SHARED) {
    window.FLAPPY_SHARED.mountGiscusComments("giscus-comments", "Part 1 · Flappy Bird CNN Deep RL Benchmark");
  }

  window.addEventListener("resize", () => renderAllCharts());
})();
