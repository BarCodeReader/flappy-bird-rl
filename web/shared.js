/* Shared UI/UX, Syntax Highlighter, Code Viewer, Table Sorter & Giscus Comments
 * Used across Part 1 (index.html), Part 2 (advanced.html), and Part 3 (algorithms.html)
 */

(function () {
  const REPO_OWNER = "BarCodeReader";
  const REPO_NAME = "flappy-bird-rl";
  const REPO_FULL = `${REPO_OWNER}/${REPO_NAME}`;
  const REPO_URL = `https://github.com/${REPO_FULL}`;

  // Central Giscus config (GitHub Discussions backed, zero-backend for GitHub Pages)
  // 1) In GitHub Repo Settings -> Features -> enable "Discussions"
  // 2) Install Giscus App: https://github.com/apps/giscus on BarCodeReader/flappy-bird-rl
  // 3) Paste the DIC_... categoryId from https://giscus.app into categoryId below
  const GISCUS_CONFIG = {
    repo: REPO_FULL,
    repoId: "R_kgDOWRU2Lg",
    category: "General",
    categoryId: "", // <-- 填入 DIC_... 后三页自动渲染实时 Giscus 评论框
    mapping: "pathname",
    strict: "0",
    reactionsEnabled: "1",
    emitMetadata: "0",
    inputPosition: "top",
    theme: "transparent_dark",
    lang: "zh-CN",
  };

  // ---------------- Toast & Clipboard ----------------
  let toastEl = null;
  let toastTimer = null;

  function showToast(message) {
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.className = "toast-banner";
      toastEl.setAttribute("role", "status");
      document.body.appendChild(toastEl);
    }
    toastEl.textContent = message;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2200);
  }

  async function copyText(text, btn) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      if (btn) {
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        btn.textContent = "✓ 已复制";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove("copied");
        }, 1600);
      }
      showToast("已复制到剪贴板");
      return true;
    } catch (_) {
      showToast("复制失败，请手动选中复制");
      return false;
    }
  }

  // ---------------- Lightweight Syntax Highlighter ----------------
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  const PY_KEYWORDS = new Set([
    "def", "class", "return", "for", "in", "if", "elif", "else", "with", "as",
    "import", "from", "and", "or", "not", "None", "True", "False", "while",
    "break", "continue", "pass", "lambda", "try", "except", "raise", "yield",
  ]);
  const PY_BUILTINS = new Set([
    "self", "super", "torch", "nn", "F", "np", "range", "reversed", "len",
    "min", "max", "float", "int", "zip", "enumerate", "Categorical", "math",
  ]);

  function highlightPythonLine(rawLine) {
    const escaped = escapeHtml(rawLine);
    // Tokenize strings, comments, decorators, words, numbers in a single pass
    const tokenRe = /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|@[A-Za-z_][\w.]*|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/gm;
    return escaped.replace(tokenRe, (m) => {
      if (m.startsWith("#")) return `<span class="tok-com">${m}</span>`;
      if (m.startsWith('"') || m.startsWith("'")) return `<span class="tok-str">${m}</span>`;
      if (m.startsWith("@")) return `<span class="tok-dec">${m}</span>`;
      if (/^\d/.test(m)) return `<span class="tok-num">${m}</span>`;
      if (PY_KEYWORDS.has(m)) return `<span class="tok-kw">${m}</span>`;
      if (PY_BUILTINS.has(m)) return `<span class="tok-bi">${m}</span>`;
      return m;
    });
  }

  function highlightBashLine(rawLine) {
    const escaped = escapeHtml(rawLine);
    if (/^\s*#/.test(rawLine)) return `<span class="tok-com">${escaped}</span>`;
    return escaped
      .replace(/^(\s*)(conda|python|pip|git)\b/, '$1<span class="tok-kw">$2</span>')
      .replace(/(\s--?[A-Za-z0-9_-]+)/g, '<span class="tok-dec">$1</span>');
  }

  function renderHighlightedCode(code, lang = "python", startLine = 1) {
    const lines = String(code).replace(/^\n+|\n+$/g, "").split("\n");
    return lines
      .map((line, i) => {
        const ln = startLine + i;
        const body = lang === "bash" ? highlightBashLine(line) : highlightPythonLine(line);
        return `<div class="code-line"><span class="code-ln">${ln}</span><span class="code-txt">${body || " "}</span></div>`;
      })
      .join("");
  }

  function githubBlobUrl(filePath, startLine, endLine) {
    const anchor = startLine ? (endLine ? `#L${startLine}-L${endLine}` : `#L${startLine}`) : "";
    return `${REPO_URL}/blob/main/${filePath}${anchor}`;
  }

  /**
   * Render a tabbed (or single) real-source code showcase inside container.
   * items: [{ id, label, file, startLine, endLine, lang, mappings: [{math, note}], code }]
   */
  function renderCodeTabs(container, items) {
    if (!container || !items || !items.length) return;
    let activeIdx = 0;

    const build = () => {
      const cur = items[activeIdx];
      const ghUrl = cur.file ? githubBlobUrl(cur.file, cur.startLine, cur.endLine) : REPO_URL;
      const rangeBadge = cur.file
        ? `${cur.file}${cur.startLine ? ` · L${cur.startLine}${cur.endLine ? `–${cur.endLine}` : ""}` : ""}`
        : "";
      const tabsHtml =
        items.length > 1
          ? `<div class="code-tabs">${items
              .map(
                (it, idx) =>
                  `<button type="button" class="code-tab-btn${idx === activeIdx ? " active" : ""}" data-idx="${idx}">${it.label}</button>`
              )
              .join("")}</div>`
          : `<div class="code-single-title">${cur.label}</div>`;

      const mapHtml =
        cur.mappings && cur.mappings.length
          ? `<div class="code-mappings">${cur.mappings
              .map(
                (m) =>
                  `<span class="code-map-chip"><strong>${escapeHtml(m.math)}</strong><span>${escapeHtml(m.note)}</span></span>`
              )
              .join("")}</div>`
          : "";

      container.innerHTML = `
        <div class="code-viewer">
          <div class="code-viewer-head">
            ${tabsHtml}
            <div class="code-viewer-actions">
              ${rangeBadge ? `<span class="code-file-badge">${escapeHtml(rangeBadge)}</span>` : ""}
              <button type="button" class="code-action-btn" data-copy="1">📋 复制代码</button>
              <a class="code-action-btn" href="${ghUrl}" target="_blank" rel="noopener">GitHub 源码 ↗</a>
            </div>
          </div>
          ${mapHtml}
          <pre class="code-pre"><code>${renderHighlightedCode(cur.code, cur.lang || "python", cur.startLine || 1)}</code></pre>
        </div>`;

      container.querySelectorAll(".code-tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeIdx = parseInt(btn.dataset.idx, 10);
          build();
        });
      });

      const copyBtn = container.querySelector('[data-copy="1"]');
      if (copyBtn) {
        copyBtn.addEventListener("click", () => copyText(cur.code.trim(), copyBtn));
      }
    };

    build();
  }

  // ---------------- Global Shell Enhancements ----------------
  function initReadingProgress() {
    if (document.querySelector(".read-progress-bar")) return;
    const bar = document.createElement("div");
    bar.className = "read-progress-bar";
    document.body.appendChild(bar);

    const update = () => {
      const doc = document.documentElement;
      const scrollable = doc.scrollHeight - doc.clientHeight;
      const pct = scrollable > 0 ? Math.min(100, Math.max(0, (window.scrollY / scrollable) * 100)) : 0;
      bar.style.width = `${pct.toFixed(1)}%`;
    };
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update, { passive: true });
    update();
  }

  function initBackToTop() {
    if (document.querySelector(".back-to-top")) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "back-to-top";
    btn.setAttribute("aria-label", "回到顶部");
    btn.title = "回到顶部";
    btn.innerHTML = "↑";
    btn.addEventListener("click", () => window.scrollTo({ top: 0, behavior: "smooth" }));
    document.body.appendChild(btn);

    const toggle = () => btn.classList.toggle("visible", window.scrollY > 380);
    window.addEventListener("scroll", toggle, { passive: true });
    toggle();
  }

  function initSidebarEnhancements() {
    const sidebar = document.querySelector(".sidebar");
    if (!sidebar) return;

    // Append GitHub repo link to sidebar footer
    const footer = sidebar.querySelector(".sidebar-footer");
    if (footer && !footer.querySelector(".sidebar-gh-link")) {
      const gh = document.createElement("a");
      gh.className = "sidebar-gh-link";
      gh.href = REPO_URL;
      gh.target = "_blank";
      gh.rel = "noopener";
      gh.innerHTML = `<svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg><span>GitHub 源码仓库 ↗</span>`;
      footer.appendChild(gh);
    }

    // Mobile drawer toggle & backdrop
    if (!document.querySelector(".mobile-nav-toggle")) {
      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "mobile-nav-toggle";
      toggleBtn.setAttribute("aria-label", "打开导航目录");
      toggleBtn.innerHTML = "☰ 导航目录";

      const backdrop = document.createElement("div");
      backdrop.className = "sidebar-backdrop";

      const closeDrawer = () => {
        sidebar.classList.remove("drawer-open");
        backdrop.classList.remove("open");
      };
      const openDrawer = () => {
        sidebar.classList.add("drawer-open");
        backdrop.classList.add("open");
      };

      toggleBtn.addEventListener("click", () => {
        if (sidebar.classList.contains("drawer-open")) closeDrawer();
        else openDrawer();
      });
      backdrop.addEventListener("click", closeDrawer);
      sidebar.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeDrawer));

      document.body.appendChild(backdrop);
      document.body.appendChild(toggleBtn);
    }
  }

  // ---------------- Sortable Table Helper ----------------
  function enhanceSortableTable(tableEl, columns, onSort) {
    if (!tableEl) return;
    const ths = tableEl.querySelectorAll("thead th");
    let sortState = { key: null, dir: "desc" };

    ths.forEach((th, idx) => {
      const col = columns[idx];
      if (!col || !col.sortable) return;
      th.classList.add("sortable-th");
      th.dataset.sortKey = col.key;
      const baseText = th.textContent.trim();
      th.innerHTML = `<span class="th-inner">${baseText}<span class="sort-ind" aria-hidden="true">⇅</span></span>`;

      th.addEventListener("click", () => {
        if (sortState.key === col.key) {
          sortState.dir = sortState.dir === "desc" ? "asc" : "desc";
        } else {
          sortState = { key: col.key, dir: col.defaultDir || "desc" };
        }
        ths.forEach((other) => {
          other.classList.remove("sort-asc", "sort-desc");
          const ind = other.querySelector(".sort-ind");
          if (ind) ind.textContent = "⇅";
        });
        th.classList.add(sortState.dir === "asc" ? "sort-asc" : "sort-desc");
        const ind = th.querySelector(".sort-ind");
        if (ind) ind.textContent = sortState.dir === "asc" ? "↑" : "↓";
        onSort(sortState.key, sortState.dir);
      });
    });
  }

  // ---------------- Giscus Comments Mount ----------------
  function mountGiscusComments(containerId, pageTitle) {
    const mount = document.getElementById(containerId);
    if (!mount) return;

    const cfg = window.GISCUS_CONFIG || GISCUS_CONFIG;
    const isConfigured = Boolean(cfg.repo && cfg.repoId && cfg.categoryId);

    if (isConfigured) {
      mount.innerHTML = "";
      const script = document.createElement("script");
      script.src = "https://giscus.app/client.js";
      script.async = true;
      script.crossOrigin = "anonymous";
      script.setAttribute("data-repo", cfg.repo);
      script.setAttribute("data-repo-id", cfg.repoId);
      script.setAttribute("data-category", cfg.category || "General");
      script.setAttribute("data-category-id", cfg.categoryId);
      script.setAttribute("data-mapping", cfg.mapping || "pathname");
      script.setAttribute("data-strict", cfg.strict || "0");
      script.setAttribute("data-reactions-enabled", cfg.reactionsEnabled || "1");
      script.setAttribute("data-emit-metadata", cfg.emitMetadata || "0");
      script.setAttribute("data-input-position", cfg.inputPosition || "top");
      script.setAttribute("data-theme", cfg.theme || "transparent_dark");
      script.setAttribute("data-lang", cfg.lang || "zh-CN");
      script.setAttribute("data-loading", "lazy");
      mount.appendChild(script);
      return;
    }

    // Clean, helpful pre-activation panel (zero broken iframe / zero console errors)
    const issueTitle = encodeURIComponent(`[讨论] ${pageTitle || document.title}`);
    const issueUrl = `${REPO_URL}/issues/new?title=${issueTitle}`;
    const settingsUrl = `${REPO_URL}/settings`;
    const giscusAppUrl = "https://github.com/apps/giscus";
    const giscusSetupUrl = `https://giscus.app/zh-CN`;

    mount.innerHTML = `
      <div class="giscus-ready-card">
        <div class="giscus-ready-head">
          <div>
            <div class="giscus-badge">Giscus · GitHub Discussions 评论模块已挂载</div>
            <h3>欢迎交流算法推导、训练调参或复现问题</h3>
            <p>
              本站已接入 <strong>Giscus（GitHub Discussions）</strong> 评论系统，支持 GitHub 一键登录、Markdown、代码块、LaTeX 数学公式与嵌套回复，三页各自独立讨论帖。
              仓库 <code>${escapeHtml(cfg.repo)}</code>（<code>repoId: ${escapeHtml(cfg.repoId)}</code>）只需在 GitHub 开启 Discussions 并授权 Giscus App，即可在本页面原地渲染实时评论框。
            </p>
          </div>
        </div>
        <div class="giscus-steps">
          <div class="giscus-step">
            <span class="giscus-step-num">1</span>
            <div>
              <strong>开启仓库 Discussions</strong>
              <p>前往仓库 Settings → Features → 勾选 <code>Discussions</code></p>
            </div>
            <a class="btn btn-secondary" href="${settingsUrl}" target="_blank" rel="noopener">前往 Settings ↗</a>
          </div>
          <div class="giscus-step">
            <span class="giscus-step-num">2</span>
            <div>
              <strong>安装 Giscus App（免费）</strong>
              <p>授权 <code>BarCodeReader/flappy-bird-rl</code> 读写 Discussions</p>
            </div>
            <a class="btn btn-secondary" href="${giscusAppUrl}" target="_blank" rel="noopener">安装 Giscus App ↗</a>
          </div>
          <div class="giscus-step">
            <span class="giscus-step-num">3</span>
            <div>
              <strong>填入 Category ID 即刻生效</strong>
              <p>在 <code>web/shared.js</code> 填入 <code>categoryId</code>（或告诉助手一键自动拉取并推送）</p>
            </div>
            <a class="btn btn-secondary" href="${giscusSetupUrl}" target="_blank" rel="noopener">打开 giscus.app ↗</a>
          </div>
        </div>
        <div class="giscus-fallback-bar">
          <span>💡 访客当前也可直接前往 GitHub 发起交流：</span>
          <a class="btn" href="${issueUrl}" target="_blank" rel="noopener">💬 前往 GitHub 留言讨论 ↗</a>
        </div>
      </div>`;
  }

  // Highlight deep-linked section briefly when navigating via hash (#ppo-card, etc.)
  function initHashFocusFlash() {
    const flash = () => {
      if (!window.location.hash) return;
      const target = document.querySelector(window.location.hash);
      if (!target) return;
      target.classList.remove("hash-highlight");
      void target.offsetWidth;
      target.classList.add("hash-highlight");
      setTimeout(() => target.classList.remove("hash-highlight"), 2200);
    };
    window.addEventListener("hashchange", flash);
    setTimeout(flash, 250);
  }

  function bootShared() {
    initReadingProgress();
    initBackToTop();
    initSidebarEnhancements();
    initHashFocusFlash();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootShared);
  } else {
    bootShared();
  }

  window.GISCUS_CONFIG = GISCUS_CONFIG;
  window.FLAPPY_SHARED = {
    REPO_URL,
    githubBlobUrl,
    showToast,
    copyText,
    escapeHtml,
    renderHighlightedCode,
    renderCodeTabs,
    enhanceSortableTable,
    mountGiscusComments,
  };
})();
