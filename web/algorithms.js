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

  initGammaWidget();
  initPPOClipWidget();
  initRadarChart();
  initScrollSpy();
})();
