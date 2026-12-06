/* ==========================================================================
   Gunpla Visual Identification Report — Interactive Data & Visualization App
   ========================================================================== */

const TIER_LABELS = {
  T1_pose: "T1 ポーズ変化",
  T2_closeup: "T2 近接・部分",
  T3_wild_bg: "T3 実環境背景",
  T4_hard_deg: "T4 高難度劣化",
};

const FAMILY_CLASS = {
  "自己教師ありViT": "ssl",
  "Vision-Language": "vl",
  "教師ありCNN": "cnn",
  "古典特徴量": "",
};

const FAMILY_BAR_CLASS = {
  "自己教師ありViT": "",
  "Vision-Language": "emerald",
  "教師ありCNN": "amber",
  "古典特徴量": "slate",
};

let DATA = null;
let currentSort = { key: "top1", asc: false };
let currentCaseTab = "rescued";

function heatStyle(val) {
  if (val >= 90) return "background:#dcfce7;color:#14532d;";
  if (val >= 76) return "background:#e0f2fe;color:#0c4a6e;";
  if (val >= 56) return "background:#fef9c3;color:#713f12;";
  if (val >= 35) return "background:#ffedd5;color:#7c2d12;";
  return "background:#fee2e2;color:#7f1d1d;";
}

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function assetUrl(path) {
  return (window.__ASSET_MAP__ && window.__ASSET_MAP__[path]) || path;
}

function fmtDelta(d, decimals = 1) {
  const s = d >= 0 ? `+${d.toFixed(decimals)}` : d.toFixed(decimals);
  return `<span class="delta-badge ${d < 0 ? "warn" : ""}">${s}</span>`;
}

// --------------------------------------------------------------------------
// 1. Top-Level Report Mode Switcher (型番識別 / 部品識別) & Scroll Progress
// --------------------------------------------------------------------------
let activeReportTab = "model";
let updateScrollSpy = () => {};

function setupScrollUI() {
  const bar = document.getElementById("scroll-progress");

  function onScroll() {
    const h = document.documentElement;
    const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
    bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;

    const navId = activeReportTab === "parts" ? "nav-parts" : "nav-model";
    const navLinks = Array.from(document.querySelectorAll(`#${navId} a`));
    const sections = navLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    const y = window.scrollY + 150;
    let activeId = sections[0]?.id;
    for (const sec of sections) {
      if (sec.offsetTop <= y) activeId = sec.id;
    }
    navLinks.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${activeId}`);
    });
  }
  updateScrollSpy = onScroll;
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

function switchReportTab(tab, pushHash = true) {
  activeReportTab = tab === "parts" ? "parts" : "model";
  const isParts = activeReportTab === "parts";
  const paneModel = document.getElementById("pane-model");
  const paneParts = document.getElementById("pane-parts");
  const navModel = document.getElementById("nav-model");
  const navParts = document.getElementById("nav-parts");
  const noteEl = document.getElementById("mode-context-note");

  if (paneModel) paneModel.classList.toggle("hidden", isParts);
  if (paneParts) paneParts.classList.toggle("hidden", !isParts);
  if (navModel) navModel.style.display = isParts ? "none" : "flex";
  if (navParts) navParts.style.display = isParts ? "flex" : "none";
  if (noteEl) {
    noteEl.textContent = isParts
      ? "対象：分解部品表 4製品×20部品＝80部品 × 3難易度＋未登録20部品"
      : "対象：完成品カタログ 100製品 × 評価100件＋未登録20件";
  }

  document.querySelectorAll("[data-report-tab]").forEach((btn) => {
    const active = btn.dataset.reportTab === activeReportTab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  if (pushHash) {
    try {
      const url = new URL(window.location.href);
      if (isParts) url.searchParams.set("tab", "parts");
      else url.searchParams.delete("tab");
      window.history.replaceState(null, "", url.pathname + url.search + (isParts ? "#p-dataset" : ""));
    } catch (_) {}
  }
  window.scrollTo({ top: 0, behavior: "instant" });
  updateScrollSpy();
}

function setupReportTabs() {
  document.querySelectorAll("[data-report-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchReportTab(btn.dataset.reportTab, true));
  });
  try {
    const url = new URL(window.location.href);
    const qTab = url.searchParams.get("tab");
    const hash = window.location.hash || "";
    if (qTab === "parts" || hash.startsWith("#p-") || hash === "#parts") {
      switchReportTab("parts", false);
    }
  } catch (_) {}
}

// --------------------------------------------------------------------------
// 2. Hero KPIs & Executive Summary Hydration (Tab 1: 型番識別)
// --------------------------------------------------------------------------
function renderSummaryKPIs() {
  const base = DATA.ablation[0];
  const best = DATA.ablation[DATA.ablation.length - 1];
  const vlm = DATA.vlm_benchmark;
  const proHyb = vlm ? vlm.rows.find((r) => r.key === "gemini_pro_pc_hybrid") : null;
  const flHyb = vlm ? vlm.rows.find((r) => r.key === "gemini_flash_pc_hybrid") : null;
  const cStudy = DATA.contour_bg_study;
  const flAdap = cStudy?.vlm_comparison?.find((r) => r.model === "Gemini Flash" && r.treatment_key === "adaptive_contour");
  const prAdap = cStudy?.vlm_comparison?.find((r) => r.model === "Gemini Pro" && r.treatment_key === "adaptive_contour");
  const top1Final = prAdap ? prAdap.hybrid_top1 : (proHyb ? proHyb.top1 : best.top1);
  const delta = (top1Final - base.top1).toFixed(1);
  const aucVec = DATA.open_set.combined_conf.auroc;
  const aucBest = prAdap ? prAdap.auroc : (DATA.open_set.gemini_pro_pc ? DATA.open_set.gemini_pro_pc.auroc : aucVec);

  document.getElementById("kpi-base-t1").textContent = `${base.top1.toFixed(1)}%`;
  document.getElementById("kpi-base-sub").textContent =
    `Top-3: ${base.top3.toFixed(1)}% / MRR: ${base.mrr.toFixed(3)}（実環境T3: ${base.tiers.T3_wild_bg.top1}%, 高難度T4: ${base.tiers.T4_hard_deg.top1}%）`;

  document.getElementById("kpi-best-t1").innerHTML =
    `${top1Final.toFixed(1)}% <span class="delta-badge">+${delta} pt</span>`;
  document.getElementById("kpi-best-sub").textContent = prAdap
    ? `ベクトル検索単独 ${best.top1}% → 適応型・輪郭強調＋背景保持 Gemini 2段階照合により Flash / Pro 双方で 91.0% 到達`
    : (proHyb
      ? `ベクトル検索単独 ${best.top1}% → 低マージン45%条件付きGemini照合により T1/T2 100%・T3 84%・T4 72%`
      : `MRR: ${best.mrr.toFixed(3)} ／ 実環境T3: ${best.tiers.T3_wild_bg.top1}% ／ 高難度T4: ${best.tiers.T4_hard_deg.top1}%`);

  document.getElementById("kpi-best-t3").textContent = `${best.top3.toFixed(1)}%`;
  document.getElementById("kpi-best-t3-sub").textContent =
    `Top-5 到達率: ${best.top5.toFixed(1)}%（上位3候補提示UIにおいて実用水準に到達）`;

  document.getElementById("kpi-auc").textContent = aucBest.toFixed(3);
  document.getElementById("kpi-auc-sub").textContent = DATA.open_set.gemini_pro_pc
    ? `ベクトル単独 ${aucVec.toFixed(3)} → 適応型 Pro ${aucBest.toFixed(3)}（Flash 減光背景輪郭は 0.987・20/20棄却）`
    : `独立未登録製品 AUROC ${DATA.open_set.breakdown?.easy_unk_auroc?.toFixed(3) || "--"}`;

  // Hydrate Executive Summary bullets with 100% real measured metrics (formal prose)
  const s2 = DATA.backbones.find((b) => b.key === "siglip2_b384");
  const s1 = DATA.backbones.find((b) => b.key === "siglip_b384");
  const cb = DATA.backbones.find((b) => b.key === "clip_vit_b32");
  const db = DATA.backbones.find((b) => b.key === "dinov2_vitb14");
  const a2 = DATA.ablation.find((a) => a.key === "A2_bbox_crop");
  const a4 = DATA.ablation.find((a) => a.key === "A4_ensemble");
  const a6 = DATA.ablation.find((a) => a.key === "A6_patch_rerank");
  const dp = DATA.dinov2_patch_discovery;
  const nf = DATA.neg_findings;

  if (s2 && s1 && cb && db) {
    document.getElementById("tk-1").innerHTML =
      `生画像・カタログ1枚登録で <strong>SigLIP 2（${s2.top1}%）</strong>・<strong>SigLIP 1（${s1.top1}%）</strong>が CLIP（${cb.top1}%）を大きく上回り、2モデル融合により <strong>${a4 ? a4.top1 : 81}%</strong> に到達しました。`;
  }
  if (a2 && nf) {
    document.getElementById("tk-2").innerHTML =
      `ピクセル背景消去（rembg）は白色装甲の欠損により <strong>${nf.pixel_rembg_siglip2.delta}pt 低下</strong>します。1次検索では<strong>BBoxクロップ＋Letterbox変換</strong>が全5モデルで最良でした（輪郭強調は2次VLM専用が適切）。`;
  }
  if (a6 && dp) {
    document.getElementById("tk-3").innerHTML =
      `グローバル特徴量検索では <strong>${dp.global_nobg}%</strong> にとどまる一方、前景パッチ MaxSim では <strong>${dp.patch_maxsim_nobg}%（+${(dp.patch_maxsim_nobg - dp.global_nobg).toFixed(1)}pt）</strong> へ向上し、上位12候補リランクにより1枚登録で <strong>${a6.top1}%</strong> を達成しました。`;
  }
  if (a6 && best && nf) {
    document.getElementById("tk-4").innerHTML =
      `正面・背面・斜めの3視点統合により <strong>Top-1 ${best.top1}% / Top-3 ${best.top3}%</strong> を記録しました。なお CSLS 中心化は <strong>${nf.csls_centering_3v.delta}pt 低下</strong>するため不採用としています。`;
  }
  if (vlm && proHyb && flHyb) {
    document.getElementById("tk-5").innerHTML = flAdap && prAdap
      ? `100件一括直接照合（80〜82%）に対し「Step 7 Top-5 ＋ 低マージン45%条件付きVLM照合」が精度・費用双方で優位です。雑多背景のみ赤輪郭線を自動付与する適応型により、<strong>Flash で Top-1 ${flAdap.hybrid_top1}%（約¥${Math.round(flHyb.cost_1k_jpy_std)}/1k件）・AUROC ${flAdap.auroc.toFixed(3)}</strong> を達成しました。`
      : `低マージン45%のみ上位5候補を VLM 照合することで <strong>Top-1 ${proHyb.top1}%（Flash ${flHyb.top1}%・約¥${Math.round(flHyb.cost_1k_jpy_std)}/1k件）</strong>、未知検知 <strong>AUROC ${aucBest.toFixed(3)}</strong> を実現します。`;
  }

  // Hydrate DINOv2 discovery box in Section 02
  if (dp) {
    const gEl = document.getElementById("dino-g-val");
    const pEl = document.getElementById("dino-p-val");
    if (gEl) gEl.textContent = `${dp.global_nobg.toFixed(1)}%`;
    if (pEl) pEl.textContent = `${dp.patch_maxsim_nobg.toFixed(1)}%（+${(dp.patch_maxsim_nobg - dp.global_nobg).toFixed(1)}pt）`;
  }
}

// --------------------------------------------------------------------------
// 3. Section 02: Backbone Bars, Sortable Table, Pareto Scatter SVG
// --------------------------------------------------------------------------
function renderBackbones() {
  const sorted = [...DATA.backbones].sort((a, b) => b.top1 - a.top1);
  const barsEl = document.getElementById("backbone-bars");
  barsEl.innerHTML = sorted
    .map((b) => {
      const barCls = FAMILY_BAR_CLASS[b.family] || "";
      return `
      <div class="bar-row">
        <div class="bar-label" title="${esc(b.method)}">
          ${esc(b.method)}
          <small>${esc(b.family)}${b.dim ? ` · ${b.dim}d` : ""}</small>
        </div>
        <div class="bar-track">
          <div class="bar-fill-top5" style="width:${b.top5}%"></div>
          <div class="bar-fill-top1 ${barCls}" style="width:${b.top1}%"></div>
        </div>
        <div class="bar-val">${b.top1.toFixed(1)}% <span>/ ${b.top5.toFixed(0)}%</span></div>
      </div>`;
    })
    .join("");

  renderBackboneTable();
  renderParetoSVG(sorted);
}

function renderBackboneTable() {
  const rows = [...DATA.backbones].sort((a, b) => {
    const k = currentSort.key;
    const va = typeof a[k] === "string" ? a[k] : Number(a[k]);
    const vb = typeof b[k] === "string" ? b[k] : Number(b[k]);
    if (va < vb) return currentSort.asc ? -1 : 1;
    if (va > vb) return currentSort.asc ? 1 : -1;
    return 0;
  });

  const bestTop1 = Math.max(...rows.map((r) => r.top1));
  const tbody = document.getElementById("backbone-tbody");
  tbody.innerHTML = rows
    .map((r) => {
      const fcls = FAMILY_CLASS[r.family] || "";
      const t1 = r.tiers.T1_pose.top1;
      const t2 = r.tiers.T2_closeup.top1;
      const t3 = r.tiers.T3_wild_bg.top1;
      const t4 = r.tiers.T4_hard_deg.top1;
      return `
      <tr class="${r.top1 === bestTop1 ? "highlight-row" : ""}">
        <td><strong>${esc(r.method)}</strong></td>
        <td><span class="family-pill ${fcls}">${esc(r.family)}</span></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.mrr.toFixed(3)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t1)}">${t1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t2)}">${t2.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t3)}">${t3.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t4)}">${t4.toFixed(0)}%</span></td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${r.same_ms_wrong_grade}件</td>
        <td class="num">${r.latency_ms.toFixed(0)}</td>
      </tr>`;
    })
    .join("");
}

function setupTableSort() {
  document.querySelectorAll("#backbone-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (currentSort.key === key) {
        currentSort.asc = !currentSort.asc;
      } else {
        currentSort = { key, asc: key === "latency_ms" || key === "method" };
      }
      renderBackboneTable();
    });
  });
}

function renderParetoSVG(models) {
  const W = 500, H = 315, padL = 48, padR = 26, padT = 22, padB = 42;
  const minLog = Math.log10(4);
  const maxLog = Math.log10(Math.max(2200, ...models.map((m) => m.latency_ms * 1.6)));
  const xOf = (ms) => {
    const lx = Math.log10(Math.max(4, ms));
    return padL + ((lx - minLog) / (maxLog - minLog)) * (W - padL - padR);
  };
  const yOf = (acc) => H - padB - (acc / 100) * (H - padT - padB);

  const colorMap = {
    "自己教師ありViT": "#1d4ed8",
    "Vision-Language": "#0f766e",
    "教師ありCNN": "#b45309",
    "古典特徴量": "#64748b",
  };

  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });
  [10, 100, 1000].forEach((ms) => {
    const x = xOf(ms);
    if (x >= padL && x <= W - padR) {
      grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#edeae3"/>`;
      grid += `<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${ms}ms</text>`;
    }
  });

  const byLat = [...models].sort((a, b) => a.latency_ms - b.latency_ms);
  const frontier = [];
  let maxSoFar = -1;
  for (const m of byLat) {
    if (m.top1 > maxSoFar) {
      frontier.push(m);
      maxSoFar = m.top1;
    }
  }
  const polyPts = frontier.map((m) => `${xOf(m.latency_ms).toFixed(1)},${yOf(m.top1).toFixed(1)}`).join(" ");

  const placed = [];
  const dots = [...models]
    .sort((a, b) => b.top1 - a.top1)
    .map((m) => {
      const cx = xOf(m.latency_ms);
      const cy = yOf(m.top1);
      const col = colorMap[m.family] || "#475569";
      const short = m.method
        .replace(" (ImageNet-1K)", "")
        .replace(" (IN-22K)", "")
        .replace(" 空間カラーヒストグラム", "")
        .replace(" 局所特徴点マッチング", "")
        .replace(" + RANSAC 幾何照合", "")
        .replace(" (Global)", "");
      const anchor = cx > W - 165 ? "end" : "start";
      const dx = anchor === "end" ? -9 : 9;
      let ly = cy + 3;
      for (const prev of placed) {
        if (Math.abs(prev.x - cx) < 120 && Math.abs(prev.y - ly) < 14) {
          ly = prev.y + 14;
        }
      }
      ly = Math.max(padT + 9, Math.min(H - padB - 6, ly));
      placed.push({ x: cx, y: ly });
      return `
      <g>
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.5"/>
        <text x="${(cx + dx).toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="9.5" font-weight="600" fill="#14171a">${esc(short)}</text>
      </g>`;
    })
    .join("");

  document.getElementById("pareto-svg-wrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="精度対推論速度のパレート散布図">
      ${grid}
      <polyline points="${polyPts}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.6"/>
      ${dots}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#5b6673">1画像あたりCPU推論時間（ms・対数スケール、左ほど高速）</text>
    </svg>`;
}

// --------------------------------------------------------------------------
// 4. Section 03: 8-Stage Cumulative Ablation + 5x3 Preprocessing + Multi-View
// --------------------------------------------------------------------------
function renderAblation() {
  const steps = DATA.ablation;
  const W = 980, H = 310, padL = 52, padR = 26, padT = 28, padB = 64;
  const n = steps.length;
  const colW = (W - padL - padR) / n;
  const yOf = (v) => H - padB - (v / 100) * (H - padT - padB);

  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });

  const t3Pts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.top3).toFixed(1)}`).join(" ");
  const bars = steps
    .map((s, i) => {
      const cx = padL + i * colW + colW / 2;
      const bw = Math.min(58, colW * 0.56);
      const y1 = yOf(s.top1);
      const h1 = H - padB - y1;
      const isLast = i === n - 1;
      const isFirst = i === 0;
      const fill = isLast ? "#0f766e" : isFirst ? "#64748b" : "#1d4ed8";
      const delta = i > 0 ? s.top1 - steps[i - 1].top1 : 0;
      const dTxt = i === 0 ? "基準" : `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;
      const [l1, l2] = (s.short_label || `${s.step}\n`).split("\n");
      return `
      <g>
        <rect x="${(cx - bw / 2).toFixed(1)}" y="${y1.toFixed(1)}" width="${bw.toFixed(1)}" height="${h1.toFixed(1)}" rx="3" fill="${fill}" opacity="${isLast ? 1 : 0.88}"/>
        <text x="${cx.toFixed(1)}" y="${(y1 - 6).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${s.top1.toFixed(1)}%</text>
        <text x="${cx.toFixed(1)}" y="${(y1 + 17).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#ffffff" font-family="IBM Plex Mono">${dTxt}</text>
        <text x="${cx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${l1}</text>
        <text x="${cx.toFixed(1)}" y="${H - padB + 35}" text-anchor="middle" font-size="10.5" fill="#5b6673">${l2 || ""}</text>
      </g>`;
    })
    .join("");

  const t3Dots = steps
    .map((s, i) => {
      const cx = padL + i * colW + colW / 2;
      const cy = yOf(s.top3);
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4" fill="#0f766e" stroke="#fff" stroke-width="1.5"/>`;
    })
    .join("");

  document.getElementById("ablation-chart-wrap").innerHTML = `
    <div class="legend-row">
      <span><i class="legend-dot" style="background:#1d4ed8"></i>棒グラフ：Top-1 正解率（バー内数値は前ステップ比）</span>
      <span><i class="legend-dot" style="background:#0f766e"></i>折れ線：Top-3 候補内正解率 ／ 最終推奨ステップ（Step 7）</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="8段階累積アブレーション精度推移">
      ${grid}
      ${bars}
      <polyline points="${t3Pts}" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="4,3"/>
      ${t3Dots}
    </svg>`;

  document.getElementById("ablation-tbody").innerHTML = steps
    .map((s, i) => {
      const d = i === 0 ? null : s.top1 - steps[i - 1].top1;
      const dHtml = d === null ? `<span style="color:var(--ink-muted)">—</span>` : fmtDelta(d, 1);
      const isLast = i === steps.length - 1;
      return `
      <tr class="${isLast ? "highlight-row" : ""}">
        <td class="num"><strong>${esc(s.step)}</strong></td>
        <td><strong>${esc(s.method)}</strong><div style="font-size:0.75rem;color:var(--ink-muted)">${esc(s.desc)}</div></td>
        <td class="num"><strong>${s.top1.toFixed(1)}%</strong></td>
        <td class="num">${dHtml}</td>
        <td class="num">${s.top3.toFixed(1)}%</td>
        <td class="num">${s.mrr.toFixed(3)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers.T1_pose.top1)}">${s.tiers.T1_pose.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers.T2_closeup.top1)}">${s.tiers.T2_closeup.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers.T3_wild_bg.top1)}">${s.tiers.T3_wild_bg.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers.T4_hard_deg.top1)}">${s.tiers.T4_hard_deg.top1.toFixed(0)}%</span></td>
        <td class="num">${s.hard_group_top1.toFixed(1)}%</td>
      </tr>`;
    })
    .join("");

  // 5-Model x 3-Method Preprocessing Comparison Table
  document.getElementById("bg-impact-wrap").innerHTML = `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead>
          <tr>
            <th>バックボーンモデル</th>
            <th class="num">① 生画像 Top-1</th>
            <th class="num">② ピクセル消去 (IS-Net)</th>
            <th class="num">③ 被写体BBoxクロップ (自然画素)</th>
            <th class="num">T3 実環境 (生 → BBox)</th>
            <th class="num">T4 高難度 (生 → BBox)</th>
          </tr>
        </thead>
        <tbody>
          ${DATA.bg_impact
            .map((r) => {
              const dNb = r.nobg - r.raw;
              const dCr = r.crop - r.raw;
              const dT3 = r.crop_t3 - r.raw_t3;
              const dT4 = r.crop_t4 - r.raw_t4;
              return `
              <tr>
                <td><strong>${esc(r.model)}</strong></td>
                <td class="num">${r.raw.toFixed(1)}%</td>
                <td class="num">${r.nobg.toFixed(1)}% ${fmtDelta(dNb, 1)}</td>
                <td class="num"><strong>${r.crop.toFixed(1)}%</strong> ${fmtDelta(dCr, 1)}</td>
                <td class="num">${r.raw_t3.toFixed(0)}% → <strong>${r.crop_t3.toFixed(0)}%</strong> ${fmtDelta(dT3, 0)}</td>
                <td class="num">${r.raw_t4.toFixed(0)}% → <strong>${r.crop_t4.toFixed(0)}%</strong> ${fmtDelta(dT4, 0)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;

  // Multi-view Comparison Table
  document.getElementById("multiview-table-wrap").innerHTML = `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead>
          <tr>
            <th>カタログ登録・集約方式</th>
            <th class="num">Top-1</th>
            <th class="num">Top-3</th>
            <th class="num">T3実環境</th>
            <th class="num">T4高難度</th>
          </tr>
        </thead>
        <tbody>
          ${DATA.multiview_comparison
            .map(
              (m, idx) => `
            <tr class="${idx === DATA.multiview_comparison.length - 1 ? "highlight-row" : ""}">
              <td>${esc(m.mode)}</td>
              <td class="num"><strong>${m.top1.toFixed(1)}%</strong></td>
              <td class="num">${m.top3.toFixed(1)}%</td>
              <td class="num">${m.t3.toFixed(0)}%</td>
              <td class="num">${m.t4.toFixed(0)}%</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

// --------------------------------------------------------------------------
// 5. Section 04: Error Analysis & Case Studies
// --------------------------------------------------------------------------
function renderErrorSection() {
  const best = DATA.ablation[DATA.ablation.length - 1];
  const rescued = DATA.kits.filter((k) => k.status === "rescued");
  const stillHard = DATA.kits.filter((k) => !k.af_hit1);
  const top3Saved = stillHard.filter((k) => k.af_hit3).length;

  document.getElementById("err-rescued").textContent = `${rescued.length} 件`;
  document.getElementById("err-remaining").textContent = `${stillHard.length} 件`;
  document.getElementById("err-remaining-sub").textContent =
    `うち ${top3Saved} 件は Top-3 候補内に正解を捕捉済み`;
  document.getElementById("err-same-ms").textContent = `${best.same_ms_wrong_grade} 件`;
  document.getElementById("err-hard-acc").textContent = `${best.hard_group_top1.toFixed(1)}%`;
  document.getElementById("err-uniq-acc").textContent =
    `単独43機体の最終 Top-1: ${best.unique_top1.toFixed(1)}%`;

  document.querySelectorAll("[data-case-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-case-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentCaseTab = btn.dataset.caseTab;
      renderCaseCards();
    });
  });

  renderCaseCards();
}

function renderCaseCards() {
  const grid = document.getElementById("case-study-grid");
  let list =
    currentCaseTab === "rescued"
      ? [...DATA.kits.filter((k) => k.status === "rescued")]
          .sort((a, b) => b.a0_rank - a.a0_rank)
          .slice(0, 6)
      : DATA.kits.filter((k) => !k.af_hit1).slice(0, 14);

  if (list.length === 0) {
    grid.innerHTML = `<div class="callout good">該当するエラー事例は0件でした（100%正解）。</div>`;
    return;
  }

  grid.innerHTML = list
    .map((k) => {
      if (currentCaseTab === "rescued") {
        const wrong = k.a0_pred;
        return `
        <article class="case-card" onclick="openKitModal('${k.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div>
              <div class="case-sub">${k.id} · ${TIER_LABELS[k.eval_tier]} · ${k.grade}</div>
              <div class="case-title">${esc(k.name)}</div>
            </div>
            <span class="badge rescued">救済済</span>
          </div>
          <div class="case-trio">
            <div class="case-thumb">
              <img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="評価画像" loading="lazy">
              <span class="case-thumb-lbl">評価画像 (Query)</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/catalog/${wrong.id}.jpg`)}" alt="Step0誤認" loading="lazy">
              <span class="case-thumb-lbl ng">Step0 誤認: ${esc(wrong.name)}</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="Step7正解" loading="lazy">
              <span class="case-thumb-lbl ok">Step7 正解 (1位)</span>
            </div>
          </div>
          <div class="case-note">
            Step 0 は <strong>${k.a0_rank}位</strong>（誤認: ${esc(wrong.name)}） → Step 7 で <strong>1位正解</strong>へ救済。
          </div>
        </article>`;
      } else {
        const pred = k.af_top3[0];
        const tag = k.af_same_ms_err
          ? `<span class="badge grade" style="background:var(--amber-soft);color:var(--amber)">同MS異グレード</span>`
          : `<span class="badge fail">別機体誤認</span>`;
        return `
        <article class="case-card" onclick="openKitModal('${k.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div>
              <div class="case-sub">${k.id} · ${TIER_LABELS[k.eval_tier]} · 正解順位 ${k.af_rank}位</div>
              <div class="case-title">${esc(k.name)}</div>
            </div>
            ${tag}
          </div>
          <div class="case-trio">
            <div class="case-thumb">
              <img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="評価画像" loading="lazy">
              <span class="case-thumb-lbl">評価画像 (Query)</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/catalog/${pred.id}.jpg`)}" alt="Step7 1位予測" loading="lazy">
              <span class="case-thumb-lbl ng">1位誤認: ${esc(pred.name)}</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="正解カタログ" loading="lazy">
              <span class="case-thumb-lbl ok">正解 (${k.af_rank}位)</span>
            </div>
          </div>
          <div class="case-note">
            ${
              k.af_same_ms_err
                ? `同機体（${esc(k.group)}）の別グレードと僅差で入替わり。${k.af_hit3 ? "Top-3内捕捉済（VLMで救済可）。" : ""}`
                : `強角度・遮蔽・背景干渉でシルエット接近。${k.af_hit3 ? "Top-3内捕捉済。" : "多視点登録やVLMが有効。"}`
            }
          </div>
        </article>`;
      }
    })
    .join("");
}

// --------------------------------------------------------------------------
// 5b. Section 04: Gemini VLM Benchmark Table & Accuracy-vs-Cost SVG
// --------------------------------------------------------------------------
function renderVlmBenchmark() {
  const vlm = DATA.vlm_benchmark;
  if (!vlm) return;
  const rows = vlm.rows;
  const fd100 = rows.find((r) => r.key === "gemini_flash_direct100");
  const proHyb = rows.find((r) => r.key === "gemini_pro_pc_hybrid");
  const flHyb = rows.find((r) => r.key === "gemini_flash_pc_hybrid");
  const proPc = vlm.pro_pattern_c;

  if (fd100) {
    document.getElementById("vlm-kpi-fd100").textContent = `${fd100.top1.toFixed(1)}%`;
    document.getElementById("vlm-kpi-fd100-sub").textContent =
      `Pro 単独は ${vlm.pro_direct100.top1.toFixed(1)}%（T4=80% だが縮小一覧でグレード誤認 ${vlm.pro_direct100.same_ms_wrong_grade}件）`;
  }
  if (proHyb) {
    document.getElementById("vlm-kpi-prohyb").innerHTML =
      `${proHyb.top1.toFixed(1)}% <span class="delta-badge">+3.0 pt</span>`;
    document.getElementById("vlm-kpi-prohyb-sub").textContent =
      `T1/T2 100%・T3 84%・T4 72%・近似57件 ${proHyb.hard_group_top1}%（約¥${Math.round(proHyb.cost_1k_jpy_std)}/1k件）`;
  }
  if (flHyb) {
    document.getElementById("vlm-kpi-flhyb").textContent = `${flHyb.top1.toFixed(1)}%`;
    document.getElementById("vlm-kpi-flhyb-sub").textContent =
      `約¥${Math.round(flHyb.cost_1k_jpy_std)}/1,000件（思考OFF時 約¥${Math.round(flHyb.cost_1k_jpy_opt)}＝1回0.03円）`;
  }
  if (proPc) {
    document.getElementById("vlm-kpi-proauc").textContent = proPc.open_set.auroc.toFixed(3);
    document.getElementById("vlm-kpi-proauc-sub").textContent =
      `独立未知 ${proPc.open_set.easy_unk_auroc.toFixed(3)} ／ 近似別グレード未知 ${proPc.open_set.hard_unk_auroc.toFixed(3)}（${proPc.open_set.direct_unk_rejected}/20 棄却）`;
  }

  document.getElementById("vlm-tbody").innerHTML = rows
    .map((r) => {
      const t = r.tiers;
      const isRec = r.key === "gemini_pro_pc_hybrid" || r.key === "gemini_flash_pc_hybrid";
      const aucTxt = r.open_set_auroc != null ? `<strong>${r.open_set_auroc.toFixed(3)}</strong>` : `<span style="color:var(--ink-muted)">—</span>`;
      const tokTxt = r.in_tokens > 0
        ? `${r.in_tokens.toLocaleString()} / ${r.out_tokens.toLocaleString()}`
        : `<span style="color:var(--ink-muted)">0 (自前)</span>`;
      const costTxt = r.cost_1k_jpy_std > 0
        ? `<strong>¥${Math.round(r.cost_1k_jpy_std).toLocaleString()}</strong><div style="font-size:0.68rem;color:var(--ink-muted)">最適化: ¥${Math.round(r.cost_1k_jpy_opt).toLocaleString()}</div>`
        : `<strong>¥0</strong><div style="font-size:0.68rem;color:var(--ink-muted)">自前推論のみ</div>`;
      const pillCls = r.mode.includes("条件") ? "vl" : r.mode.includes("単独") ? "cnn" : r.mode.includes("ベクトル") ? "ssl" : "";
      const latParts = r.api_latency_note.split("（");
      const latHtml = latParts.length > 1
        ? `<strong>${esc(latParts[0])}</strong><div style="font-size:0.68rem;color:var(--ink-muted)">（${esc(latParts.slice(1).join("（"))}</div>`
        : esc(r.api_latency_note);
      return `
      <tr class="${isRec ? "highlight-row" : ""}">
        <td>
          <span class="family-pill ${pillCls}" style="margin-bottom:3px;display:inline-block;">${esc(r.mode)}</span><br>
          <strong>${esc(r.name)}</strong>
          <div style="font-size:0.69rem;color:var(--ink-muted)">${esc(r.opt_note)}</div>
        </td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose)}">${t.T1_pose.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup)}">${t.T2_closeup.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg)}">${t.T3_wild_bg.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg)}">${t.T4_hard_deg.toFixed(0)}%</span></td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${aucTxt}</td>
        <td class="num">${latHtml}</td>
        <td class="num">${tokTxt}</td>
        <td class="num">${costTxt}</td>
      </tr>`;
    })
    .join("");

  // Accuracy vs Cost/1k JPY Scatter SVG
  const W = 500, H = 290, padL = 48, padR = 26, padT = 22, padB = 42;
  const minLog = Math.log10(8);
  const maxLog = Math.log10(5500);
  const xOf = (yen) => {
    const lx = Math.log10(Math.max(10, yen));
    return padL + ((lx - minLog) / (maxLog - minLog)) * (W - padL - padR);
  };
  const yOf = (acc) => H - padB - ((acc - 75) / 20) * (H - padT - padB);

  let grid = "";
  [75, 80, 85, 90, 95].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });
  [
    [10, "¥0(自前)"],
    [100, "¥100"],
    [500, "¥500"],
    [1000, "¥1,000"],
    [3500, "¥3,500"],
  ].forEach(([yen, lbl]) => {
    const x = xOf(yen);
    grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#edeae3"/>`;
    grid += `<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="9.5" fill="#5b6673" font-family="IBM Plex Mono">${lbl}</text>`;
  });

  const pts = [
    { key: "step7_vec", label: "Step 7 (¥0)", xVal: 10, col: "#1d4ed8", dy: 4, dx: 9, anc: "start" },
    { key: "gemini_flash_pc_hybrid", label: "Flash 条件付き45% (¥80)", xVal: null, col: "#0f766e", dy: -9, dx: -8, anc: "end" },
    { key: "gemini_flash_pc_all", label: "Flash 全件 (¥179)", xVal: null, col: "#0f766e", dy: 17, dx: 0, anc: "middle" },
    { key: "gemini_flash_direct100", label: "Flash 単独100件 (¥610)", xVal: null, col: "#b45309", dy: 4, dx: -9, anc: "end" },
    { key: "gemini_pro_pc_hybrid", label: "Pro 条件付き45% (¥696)", xVal: null, col: "#1d4ed8", dy: -12, dx: 0, anc: "middle" },
    { key: "gemini_pro_pc_all", label: "Pro 全件 (¥1,547)", xVal: null, col: "#4f46e5", dy: 18, dx: 38, anc: "end" },
    { key: "gemini_pro_direct100", label: "Pro 単独100件 (¥3,488)", xVal: null, col: "#c81e1e", dy: 15, dx: -9, anc: "end" },
  ];

  const dots = pts
    .map((p) => {
      const r = rows.find((x) => x.key === p.key);
      if (!r) return "";
      const cx = xOf(p.xVal != null ? p.xVal : r.cost_1k_jpy_std);
      const cy = yOf(r.top1);
      return `
      <g>
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="${p.col}" stroke="#fff" stroke-width="1.6"/>
        <text x="${(cx + p.dx).toFixed(1)}" y="${(cy + p.dy).toFixed(1)}" text-anchor="${p.anc}" font-size="9.5" font-weight="700" fill="#14171a">${esc(p.label)} · ${r.top1.toFixed(0)}%</text>
      </g>`;
    })
    .join("");

  document.getElementById("vlm-cost-svg-wrap").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="Gemini VLMの精度対1000件あたりAPI費用">
      ${grid}
      <line x1="${padL}" y1="${yOf(95)}" x2="${W - padR}" y2="${yOf(95)}" stroke="#0f766e" stroke-dasharray="4,4" opacity="0.5"/>
      <text x="${W - padR - 4}" y="${yOf(95) + 12}" text-anchor="end" font-size="9" fill="#0f766e" font-family="IBM Plex Mono">Top-5 候補上限 = 95.0%</text>
      ${dots}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#5b6673">1,000クエリあたり標準API費用（円・対数スケール、左上ほど費用対効果が高い）</text>
    </svg>`;
}

// --------------------------------------------------------------------------
// 5c. Contour-Emphasized + Surrounding Background Study (Embeddings + VLM)
// --------------------------------------------------------------------------
function renderContourBgStudy() {
  const study = DATA.contour_bg_study;
  if (!study) return;

  const cols = [
    { key: "raw", label: "① 生画像" },
    { key: "nobg", label: "② rembg切抜" },
    { key: "crop", label: "③ BBoxクロップ" },
    { key: "contour_line", label: "④ 赤輪郭線+背景" },
    { key: "bbox_overlay", label: "⑤ 赤枠+背景" },
    { key: "contour_dim_bg", label: "⑥ 輪郭+減光BG" },
    { key: "dim_bg_noline", label: "⑦ 減光BG(線なし)" },
    { key: "optical_halo", label: "⑧ 光学ハロー" },
  ];

  // 1. 5 Models x 8 Methods Matrix
  const matWrap = document.getElementById("contour-matrix-wrap");
  if (matWrap && study.matrix_5x8) {
    matWrap.innerHTML = `
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="matrix8-table">
          <thead>
            <tr>
              <th>モデル</th>
              ${cols.map((c) => `<th class="num">${c.label}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${study.matrix_5x8
              .map((r) => {
                const rawV = r.raw.top1;
                const bestV = Math.max(...cols.map((c) => r[c.key].top1));
                return `
                <tr>
                  <td><strong>${esc(r.model)}</strong></td>
                  ${cols
                    .map((c) => {
                      const v = r[c.key].top1;
                      const d = v - rawV;
                      const isBest = v === bestV;
                      const dStr = c.key === "raw" ? "" : `<div style="font-size:0.66rem;">${fmtDelta(d, 1)}</div>`;
                      return `<td class="num" style="${isBest ? "background:var(--emerald-soft);" : ""}">${isBest ? `<strong>${v.toFixed(1)}%</strong>` : `${v.toFixed(1)}%`}${dStr}</td>`;
                    })
                    .join("")}
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  // 2. SigLIP 2 Tier Breakdown + Both-Side Catalog Comparison
  const tbWrap = document.getElementById("contour-tier-both-wrap");
  if (tbWrap && study.matrix_5x8 && study.both_side_siglip2) {
    const s2 = study.matrix_5x8[0];
    const bs = study.both_side_siglip2;
    const bsLabels = {
      contour_line: "④ 赤輪郭線＋背景",
      contour_dim_bg: "⑥ 輪郭＋減光BG",
      dim_bg_noline: "⑦ 減光BG（線なし）",
      optical_halo: "⑧ 光学ハロー＋背景",
    };
    tbWrap.innerHTML = `
      <div class="table-wrap" style="margin-bottom:14px;">
        <table class="matrix8-table">
          <thead>
            <tr>
              <th>SigLIP 2 前処理（1枚登録）</th>
              <th class="num">Top-1</th>
              <th class="num">T1</th>
              <th class="num">T2</th>
              <th class="num">T3実環境</th>
              <th class="num">T4高難度</th>
              <th class="num">近似57</th>
            </tr>
          </thead>
          <tbody>
            ${cols
              .map((c) => {
                const d = s2[c.key];
                const t = d.tiers;
                const isBest = d.top1 === Math.max(...cols.map((x) => s2[x.key].top1));
                return `
                <tr class="${isBest ? "highlight-row" : ""}">
                  <td><strong>${c.label}</strong></td>
                  <td class="num"><strong>${d.top1.toFixed(1)}%</strong></td>
                  <td class="num">${t.T1_pose.toFixed(0)}%</td>
                  <td class="num">${t.T2_closeup.toFixed(0)}%</td>
                  <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg)}">${t.T3_wild_bg.toFixed(0)}%</span></td>
                  <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg)}">${t.T4_hard_deg.toFixed(0)}%</span></td>
                  <td class="num">${d.hard_group_top1.toFixed(1)}%</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      <div style="font-size:0.78rem;font-weight:700;color:var(--ink);margin-bottom:6px;">カタログ側にも同じ輪郭強調を適用した「両面適用」比較（SigLIP 2）</div>
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="matrix8-table">
          <thead>
            <tr>
              <th>輪郭強調方式</th>
              <th class="num">クエリのみ適用</th>
              <th class="num">カタログ＋クエリ両面</th>
              <th class="num">差分</th>
            </tr>
          </thead>
          <tbody>
            ${Object.entries(bsLabels)
              .map(([k, lbl]) => {
                const qo = bs[k].query_only.top1;
                const bo = bs[k].both_sides.top1;
                return `
                <tr>
                  <td>${lbl}</td>
                  <td class="num">${qo.toFixed(1)}%</td>
                  <td class="num"><strong>${bo.toFixed(1)}%</strong></td>
                  <td class="num">${fmtDelta(bo - qo, 1)}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  // 3. Step 7 Pipeline Replacement & Fusion Table
  const s7Wrap = document.getElementById("contour-step7-wrap");
  if (s7Wrap && study.step7_integration) {
    const entries = Object.entries(study.step7_integration);
    const baseT1 = study.step7_integration.step7_baseline_bbox_crop.top1;
    const bestT1 = Math.max(...entries.map(([, d]) => d.top1));
    s7Wrap.innerHTML = `
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="matrix8-table">
          <thead>
            <tr>
              <th>Step 7 構成バリエーション</th>
              <th class="num">Top-1</th>
              <th class="num">Top-3</th>
              <th class="num">T3</th>
              <th class="num">T4</th>
              <th class="num">近似57</th>
              <th class="num">未知AUC</th>
            </tr>
          </thead>
          <tbody>
            ${entries
              .map(([k, d]) => {
                const isBase = k === "step7_baseline_bbox_crop";
                const isBest = d.top1 === bestT1 && !isBase;
                return `
                <tr class="${isBase || isBest ? "highlight-row" : ""}">
                  <td><strong>${esc(d.label)}</strong></td>
                  <td class="num"><strong>${d.top1.toFixed(1)}%</strong>${isBase ? "" : ` ${fmtDelta(d.top1 - baseT1, 1)}`}</td>
                  <td class="num">${d.top3.toFixed(1)}%</td>
                  <td class="num">${d.tiers.T3_wild_bg.toFixed(0)}%</td>
                  <td class="num">${d.tiers.T4_hard_deg.toFixed(0)}%</td>
                  <td class="num">${d.hard_group_top1.toFixed(1)}%</td>
                  <td class="num">${d.open_set_auroc.toFixed(3)}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  // 4. Gemini VLM Contour+BG Blind Comparison Table
  const vlmBody = document.getElementById("vlm-contour-tbody");
  if (vlmBody && study.vlm_comparison && study.vlm_comparison.length > 0) {
    const baseByModel = {};
    study.vlm_comparison.forEach((r) => {
      if (r.treatment_key === "raw_bg") baseByModel[r.model] = r;
    });
    vlmBody.innerHTML = study.vlm_comparison
      .map((r) => {
        const b = baseByModel[r.model];
        const dAll = r.treatment_key === "raw_bg" ? "" : ` ${fmtDelta(r.always_top1 - b.always_top1, 1)}`;
        const dHyb = r.treatment_key === "raw_bg" ? "" : ` ${fmtDelta(r.hybrid_top1 - b.hybrid_top1, 1)}`;
        const isBase = r.treatment_key === "raw_bg";
        const pillCls = r.model.includes("Pro") ? "vl" : "ssl";
        const t = r.tiers;
        return `
        <tr class="${!isBase && r.always_top1 > b.always_top1 ? "highlight-row" : ""}">
          <td>
            <span class="family-pill ${pillCls}" style="margin-bottom:2px;display:inline-block;">${esc(r.model)}</span><br>
            <strong>${esc(r.treatment)}</strong>
          </td>
          <td class="num"><strong>${r.always_top1.toFixed(1)}%</strong>${dAll}</td>
          <td class="num"><strong>${r.hybrid_top1.toFixed(1)}%</strong>${dHyb}</td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose)}">${t.T1_pose.toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup)}">${t.T2_closeup.toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg)}">${t.T3_wild_bg.toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg)}">${t.T4_hard_deg.toFixed(0)}%</span></td>
          <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
          <td class="num"><strong>${r.auroc.toFixed(3)}</strong></td>
          <td class="num">${r.unk_rejected} / 20</td>
        </tr>`;
      })
      .join("");
  }

  // Dynamic Verdict Callouts if provided in JSON
  if (study.emb_verdict_html) {
    const el = document.getElementById("contour-emb-verdict");
    if (el) el.innerHTML = study.emb_verdict_html;
  }
  if (study.vlm_verdict_html) {
    const el = document.getElementById("vlm-contour-verdict");
    if (el) el.innerHTML = study.vlm_verdict_html;
  }
}

// --------------------------------------------------------------------------
// 6. Section 06: Open-Set ROC SVG & Interactive Threshold Simulator
// --------------------------------------------------------------------------
function renderOpenSet() {
  const os = DATA.open_set;
  const W = 480, H = 310, padL = 48, padR = 20, padT = 20, padB = 42;
  const xOf = (v) => padL + v * (W - padL - padR);
  const yOf = (v) => H - padB - v * (H - padT - padB);

  let grid = "";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const x = xOf(v), y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#edeae3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
    grid += `<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
  });

  const curves = [];
  if (os.gemini_pro_pc) {
    curves.push({ key: "gemini_pro_pc", label: `Gemini Pro 2段階 (AUC ${os.gemini_pro_pc.auroc.toFixed(3)})`, col: "#1d4ed8", w: 2.8, dash: "" });
  }
  if (os.gemini_flash_pc) {
    curves.push({ key: "gemini_flash_pc", label: `Gemini Flash 2段階 (AUC ${os.gemini_flash_pc.auroc.toFixed(3)})`, col: "#0f766e", w: 2.4, dash: "" });
  }
  curves.push(
    { key: "combined_conf", label: `ベクトル統合信頼度 (AUC ${os.combined_conf.auroc.toFixed(3)})`, col: "#b45309", w: 2.0, dash: "5,3" },
    { key: "margin_t1_t2", label: `ベクトル マージン (AUC ${os.margin_t1_t2.auroc.toFixed(3)})`, col: "#64748b", w: 1.5, dash: "3,3" },
    { key: "raw_top1", label: `ベクトル Raw Top-1 (AUC ${os.raw_top1.auroc.toFixed(3)})`, col: "#94a3b8", w: 1.4, dash: "2,3" }
  );

  const paths = curves
    .map((c) => {
      const pts = os[c.key].roc.map((p) => `${xOf(p.fpr).toFixed(1)},${yOf(p.tpr).toFixed(1)}`).join(" ");
      return `<polyline points="${pts}" fill="none" stroke="${c.col}" stroke-width="${c.w}" ${c.dash ? `stroke-dasharray="${c.dash}"` : ""}/>`;
    })
    .join("");

  document.getElementById("roc-svg-wrap").innerHTML = `
    <div class="legend-row">
      ${curves.map((c) => `<span><i class="legend-dot" style="background:${c.col}"></i>${c.label}</span>`).join("")}
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="未知製品検知ROC曲線">
      ${grid}
      <line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(1)}" y2="${yOf(1)}" stroke="#cbd5e1" stroke-dasharray="4,4"/>
      ${paths}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#5b6673">未知キットの誤受容率 (FPR) ／ 縦軸：登録済キットの正受容率 (TPR)</text>
    </svg>`;

  if (os.breakdown && os.gemini_pro_pc) {
    document.getElementById("openset-breakdown-note").innerHTML =
      `<strong>分離性能の差：</strong><ul class="short-list">` +
      `<li><strong>ベクトル単体</strong>：独立未知 <strong>${os.breakdown.easy_unk_auroc.toFixed(3)}</strong> ／ 同MS別グレード未知 <strong>${os.breakdown.hard_unk_auroc.toFixed(3)}</strong></li>` +
      `<li><strong>Gemini 2段階</strong>：Pro で独立未知 <strong>${os.gemini_pro_pc.easy_unk_auroc.toFixed(3)}</strong>・近似未知 <strong>${os.gemini_pro_pc.hard_unk_auroc.toFixed(3)}</strong>（Flash 全体 <strong>${os.gemini_flash_pc.auroc.toFixed(3)}</strong>）</li>` +
      `</ul>`;
  }

  // Interactive 3-mode threshold slider (Gemini Pro / Gemini Flash / Vector-Only)
  let simMode = os.gemini_pro_pc ? "gemini_pro_pc" : "combined_conf";
  const slider = document.getElementById("thr-slider");
  const thrLabel = document.getElementById("thr-label");
  const modeNames = {
    gemini_pro_pc: "Gemini Pro 確信度",
    gemini_flash_pc: "Gemini Flash 確信度",
    combined_conf: "ベクトル統合信頼度",
  };

  function configureSim() {
    const obj = os[simMode] || os.combined_conf;
    const kScores = obj.known_scores;
    const uScores = obj.unk_scores;
    const allS = [...kScores, ...uScores];
    const minS = Math.floor(Math.min(...allS) * 100) / 100;
    const maxS = Math.ceil(Math.max(...allS) * 100) / 100;
    slider.min = minS.toFixed(2);
    slider.max = maxS.toFixed(2);
    slider.value = Math.min(maxS, Math.max(minS, obj.best_thr)).toFixed(2);
    if (thrLabel) thrLabel.textContent = `判定閾値（${modeNames[simMode]}）:`;
    updateSim();
  }

  function updateSim() {
    const obj = os[simMode] || os.combined_conf;
    const kScores = obj.known_scores;
    const uScores = obj.unk_scores;
    const thr = parseFloat(slider.value);
    document.getElementById("thr-val").textContent = thr.toFixed(2);
    const tp = kScores.filter((s) => s >= thr).length;
    const fn = kScores.length - tp;
    const fp = uScores.filter((s) => s >= thr).length;
    const tn = uScores.length - fp;
    document.getElementById("sim-tpr").textContent = `${((tp / kScores.length) * 100).toFixed(1)}%`;
    document.getElementById("sim-tnr").textContent = `${((tn / uScores.length) * 100).toFixed(1)}%`;
    document.getElementById("sim-fp").textContent = `${fp} / ${uScores.length}`;
    document.getElementById("sim-fn").textContent = `${fn} / ${kScores.length}`;
  }

  slider.addEventListener("input", updateSim);
  document.querySelectorAll("[data-sim-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-sim-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      simMode = btn.dataset.simMode;
      configureSim();
    });
  });
  configureSim();

  // Unknowns table
  const unkSorted = [...DATA.unknowns].sort((a, b) => b.top1_score - a.top1_score);
  document.getElementById("unknown-tbody").innerHTML = unkSorted
    .map((u) => {
      const diffBadge =
        u.difficulty === "HARD_UNK"
          ? `<span class="badge grade" style="background:var(--vermilion-soft);color:var(--vermilion)">高難度近似</span>`
          : `<span class="badge grade">独立機体</span>`;
      return `
      <tr>
        <td class="num">${u.id}</td>
        <td>
          <div style="display:flex;align-items:center;gap:9px;">
            <img src="${assetUrl(`assets/unknown/${u.id}.jpg`)}" alt="${esc(u.name)}" style="width:36px;height:44px;object-fit:cover;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <strong>${esc(u.name)}</strong>
          </div>
        </td>
        <td>${diffBadge}</td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;">
            <img src="${assetUrl(`assets/catalog/${u.closest_cat_id}.jpg`)}" alt="${esc(u.closest_cat_name)}" style="width:32px;height:40px;object-fit:cover;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <span>${esc(u.closest_cat_name)} <span class="num" style="color:var(--ink-muted)">(${u.closest_cat_id})</span></span>
          </div>
        </td>
        <td class="num"><strong>${u.top1_score.toFixed(3)}</strong></td>
        <td class="num">${u.margin.toFixed(3)}</td>
      </tr>`;
    })
    .join("");
}

// --------------------------------------------------------------------------
// 7. Section 06: 100-Kit Interactive Benchmark Explorer & Modal
// --------------------------------------------------------------------------
function renderExplorer() {
  const searchEl = document.getElementById("exp-search");
  const tierEl = document.getElementById("exp-tier");
  const gradeEl = document.getElementById("exp-grade");
  const groupEl = document.getElementById("exp-group");
  const statusEl = document.getElementById("exp-status");

  function draw() {
    const q = searchEl.value.trim().toLowerCase();
    const tier = tierEl.value;
    const grade = gradeEl.value;
    const grp = groupEl ? groupEl.value : "ALL";
    const st = statusEl.value;

    const filtered = DATA.kits.filter((k) => {
      if (tier !== "ALL" && k.eval_tier !== tier) return false;
      if (grade !== "ALL" && k.grade !== grade) return false;
      if (grp === "HARD_ONLY" && !k.is_hard_group) return false;
      if (grp !== "ALL" && grp !== "HARD_ONLY" && k.group !== grp) return false;
      if (st === "rescued" && k.status !== "rescued") return false;
      if (st === "still_hard" && k.af_hit1) return false;
      if (st === "both_ok" && k.status !== "both_ok") return false;
      if (q) {
        const hay = `${k.id} ${k.name} ${k.series} ${k.grade} ${k.group}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    document.getElementById("exp-count").textContent = `${filtered.length} / ${DATA.kits.length} 件`;
    document.getElementById("kit-grid").innerHTML = filtered
      .map((k) => {
        let bHtml = `<span class="badge ok">Step7 ○</span>`;
        if (k.status === "rescued") bHtml = `<span class="badge rescued">救済 ○</span>`;
        else if (!k.af_hit1) bHtml = `<span class="badge fail">Step7 ${k.af_rank}位</span>`;
        return `
        <article class="kit-card" onclick="openKitModal('${k.id}')">
          <div class="kit-card-imgs">
            <img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="${esc(k.name)} カタログ" loading="lazy">
            <img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="${esc(k.name)} 評価画像" loading="lazy">
          </div>
          <div class="kit-card-body">
            <div class="kit-badges">
              <span class="badge grade">${k.id} · ${k.grade}</span>
              ${bHtml}
            </div>
            <div class="kit-name">${esc(k.name)}</div>
            <div class="kit-meta-row">
              <span>${TIER_LABELS[k.eval_tier]}</span>
              <span>S0:${k.a0_rank}位 → S7:${k.af_rank}位</span>
            </div>
          </div>
        </article>`;
      })
      .join("");
  }

  [searchEl, tierEl, gradeEl, groupEl, statusEl].filter(Boolean).forEach((el) => el.addEventListener("input", draw));
  draw();
}

window.openKitModal = function (kid) {
  const k = DATA.kits.find((x) => x.id === kid);
  if (!k) return;
  document.getElementById("modal-sub").textContent =
    `${k.id} · ${k.grade} · ${k.series} · ${TIER_LABELS[k.eval_tier]}${k.is_hard_group ? ` · 近似クラスタ: ${k.group}` : ""}`;
  document.getElementById("modal-title").textContent = k.name;
  document.getElementById("modal-cat-img").src = assetUrl(`assets/catalog/${k.id}.jpg`);
  document.getElementById("modal-eval-img").src = assetUrl(`assets/eval/${k.id}.jpg`);
  document.getElementById("modal-eval-cap").textContent =
    `評価クエリ（${TIER_LABELS[k.eval_tier]}）${k.eval_caption ? `：${k.eval_caption.slice(0, 48)}` : ""}`;

  document.getElementById("modal-comparison").innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:12px;padding:10px 12px;background:var(--surface-alt);border-radius:6px;">
      <span><strong>Step 0 (CLIP-B32):</strong> 正解順位 <span class="num">${k.a0_rank}位</span>（1位予測: ${esc(k.a0_pred.name)}）</span>
      <span><strong>Step 3 (LB+クロップTTA):</strong> 正解順位 <span class="num">${k.a3_rank}位</span></span>
      <span><strong>Step 6 (1枚到達点):</strong> 正解順位 <span class="num">${k.a6_rank}位</span></span>
      <span><strong>Step 7 (最終推奨):</strong> 正解順位 <span class="num" style="color:${k.af_hit1 ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${k.af_rank}位</span></span>
    </div>`;

  document.getElementById("modal-cands").innerHTML = k.af_top3
    .map(
      (c, i) => `
    <div class="cand-row ${c.id === k.id ? "is-gt" : ""}">
      <div class="num" style="font-weight:700;text-align:center;">#${i + 1}</div>
      <img src="${assetUrl(`assets/catalog/${c.id}.jpg`)}" alt="${esc(c.name)}">
      <div>
        <div style="font-weight:700;font-size:0.86rem;">${esc(c.name)} ${c.id === k.id ? '<span class="badge ok">正解</span>' : ""}</div>
        <div class="num" style="font-size:0.74rem;color:var(--ink-muted);">${c.id} · ${c.grade}</div>
      </div>
      <div class="num" style="text-align:right;font-weight:700;">${c.score.toFixed(3)}</div>
    </div>`
    )
    .join("");

  document.getElementById("modal-source-link").innerHTML =
    `出典レビュー参照: <a href="${esc(k.page_url)}" target="_blank" rel="noopener">${esc(k.page_url)}</a>`;

  document.getElementById("kit-modal").classList.add("open");
};

function setupModal() {
  const modal = document.getElementById("kit-modal");
  document.getElementById("modal-close").addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") modal.classList.remove("open");
  });
}

function setupDownloadButtons() {
  document.querySelectorAll(".dl-pack-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const encUrl = btn.dataset.encUrl;
      const saveName = btn.dataset.saveName;
      const statusEl = btn.parentElement.querySelector(".dl-status");
      if (typeof window.__DOWNLOAD_ENCRYPTED_FILE__ !== "function") {
        if (statusEl) statusEl.textContent = "※暗号化公開ページ（GitHub Pages）上でログイン後にダウンロードできます。";
        return;
      }
      btn.disabled = true;
      const origText = btn.textContent;
      btn.textContent = "処理中...";
      try {
        await window.__DOWNLOAD_ENCRYPTED_FILE__(encUrl, saveName, (msg) => {
          if (statusEl) {
            statusEl.style.color = "var(--cobalt)";
            statusEl.textContent = msg;
          }
        });
        if (statusEl) statusEl.style.color = "var(--emerald)";
      } catch (err) {
        if (statusEl) {
          statusEl.style.color = "var(--vermilion)";
          statusEl.textContent = `エラー: ${err.message}`;
        }
      } finally {
        btn.disabled = false;
        btn.textContent = origText;
      }
    });
  });
}

// ==========================================================================
// 8. TAB 2: FINE-GRAINED PARTS IDENTIFICATION (部品識別・分解部品表 80部品)
// ==========================================================================
const PART_TIER_LABELS = {
  "P-T1": "P-T1 基準単体",
  "P-T2": "P-T2 任意回転+照明",
  "P-T3": "P-T3 実環境作業台",
};

const PART_CAT_LABELS = {
  armor_color: "有彩色・特徴外装",
  armor_white: "白・単色外装",
  frame_gray: "濃灰フレーム・関節",
  weapon_equip: "武装・シールド・装備",
};

const KIT_SHORT_LABELS = {
  h191: "HGUC RX-78-2",
  h234: "HGUC シャアザクII",
  wmh03: "HG エアリアル",
  h171: "HGCE ストライク",
};

function partKitShort(p) {
  return p.kit_short || KIT_SHORT_LABELS[p.slug] || p.kit_name || "";
}

let currentPartCaseTab = "rescued";

function renderPartsReport() {
  const pb = DATA && DATA.parts_benchmark;
  if (!pb) return;
  renderPartsSummary(pb);
  renderPartsBackbones(pb);
  renderPartsAblation(pb);
  renderPartsFormats(pb);
  renderPartsVlm(pb);
  renderPartsAdvancedOpt(pb);
  renderPartsErrors(pb);
  renderPartsOpenSet(pb);
  renderPartsExplorer(pb);
}

// --------------------------------------------------------------------------
// 8a. Tab 2 Summary KPIs & Executive Takeaways
// --------------------------------------------------------------------------
function renderPartsSummary(pb) {
  const base = pb.ablation_runner[0];
  const vecBest = pb.ablation_runner[pb.ablation_runner.length - 1];
  const vlm = pb.vlm_benchmark;
  const rows = vlm ? vlm.rows : [];
  const flCond = rows.find((r) => r.key === "flash_runner_cond");
  const prCond = rows.find((r) => r.key === "pro_runner_cond");
  const flAdap = rows.find((r) => r.key === "flash_runner_adaptive");
  const prAdap = rows.find((r) => r.key === "pro_runner_adaptive");
  const flAll = rows.find((r) => r.key === "flash_runner_all");
  const prAll = rows.find((r) => r.key === "pro_runner_all");

  const vlmCandidates = [prAdap, prCond, prAll, flAdap, flCond, flAll].filter(Boolean);
  const vlmTop = vlmCandidates.length > 0
    ? vlmCandidates.reduce((a, b) => (b.top1 > a.top1 ? b : a), vlmCandidates[0])
    : null;

  const vecDelta = (vecBest.top1 - base.top1).toFixed(1);
  const aucVec = pb.open_set.combined_conf.auroc;
  const aucPro = pb.open_set.gemini_pro_pc ? pb.open_set.gemini_pro_pc.auroc : null;
  const aucFl = pb.open_set.gemini_flash_pc ? pb.open_set.gemini_flash_pc.auroc : null;
  const aucBest = Math.max(aucVec, aucPro || 0, aucFl || 0);

  document.getElementById("pkpi-base-t1").textContent = `${base.top1.toFixed(1)}%`;
  document.getElementById("pkpi-base-sub").textContent =
    `横断 Top-5: ${base.top5.toFixed(1)}% ／ 製品内20部品 Top-1: ${base.within_kit_top1.toFixed(1)}%（P-T3: ${base.tiers["P-T3"].top1.toFixed(1)}%）`;

  document.getElementById("pkpi-vec-t1").innerHTML =
    `${vecBest.top1.toFixed(1)}% <span class="delta-badge">+${vecDelta} pt</span>`;
  document.getElementById("pkpi-vec-sub").textContent =
    `横断 Top-3: ${vecBest.top3.toFixed(1)}% ／ Top-5: ${vecBest.top5.toFixed(1)}% ／ 製品内20部品 Top-1: ${vecBest.within_kit_top1.toFixed(1)}%`;

  if (vlmTop) {
    const vlmDelta = (vlmTop.top1 - base.top1).toFixed(1);
    document.getElementById("pkpi-vlm-t1").innerHTML =
      `${vlmTop.top1.toFixed(1)}% <span class="delta-badge">+${vlmDelta} pt</span>`;
    document.getElementById("pkpi-vlm-sub").textContent =
      `P-Step 5 (${vecBest.top1.toFixed(1)}%) → ${vlmTop.key.includes("pro") ? "Gemini Pro" : "Gemini Flash"} 2段階照合（条件付き対象率 ${vlm.call_rate_pct}%）`;
  } else {
    document.getElementById("pkpi-vlm-t1").textContent = `${vecBest.top1.toFixed(1)}%`;
  }

  document.getElementById("pkpi-auc").textContent = aucBest.toFixed(3);
  document.getElementById("pkpi-auc-sub").textContent = aucPro != null
    ? `ベクトル単独 ${aucVec.toFixed(3)} → Gemini Pro ${aucPro.toFixed(3)} ／ Flash ${(aucFl ?? 0).toFixed(3)}`
    : `独立未登録部品 ${pb.open_set.combined_conf.easy_unk_auroc.toFixed(3)} ／ 近似未登録 ${pb.open_set.combined_conf.hard_unk_auroc.toFixed(3)}`;

  // Hydrate 5 executive takeaways dynamically from actual benchmark results
  const s2_0 = pb.backbone_runner.find((b) => b.key === "siglip2_raw_0");
  const s2_r4 = pb.backbone_runner.find((b) => b.key === "siglip2_rot4");
  const dg_r4 = pb.backbone_runner.find((b) => b.key === "dinov2b_rot4");
  const dp_r4 = pb.backbone_runner.find((b) => b.key === "dinov2b_patch_rot4");
  const p1 = pb.ablation_runner.find((a) => a.key === "P1_bbox_lb");
  const p2 = pb.ablation_runner.find((a) => a.key === "P2_rot4");
  const fmtMan = pb.catalog_formats.find((f) => f.key === "manual_p5");
  const fmtRun = pb.catalog_formats.find((f) => f.key === "runner_p5");
  const fmtComb = pb.catalog_formats.find((f) => f.key === "combined_p5");

  if (p1 && p2 && s2_0 && s2_r4) {
    document.getElementById("ptk-1").innerHTML =
      `単体部品には一定の天地が存在しないため、0°単一登録（P-Step 1: <strong>${p1.top1.toFixed(1)}%</strong>）に対し、カタログを 0°/90°/180°/270° の4方向へ展開する回転不変インデックス（P-Step 2）のみで <strong>${p2.top1.toFixed(1)}%（+${(p2.top1 - p1.top1).toFixed(1)}pt）</strong> へと大幅に改善しました。`;
  }
  const s1_r4 = pb.backbone_runner.find((b) => b.key === "siglip1_rot4");
  if (dg_r4 && dp_r4 && s2_r4 && s1_r4) {
    document.getElementById("ptk-2").innerHTML =
      `剛体である単体部品では DINOv2 単体も完成品時（22.0%）から <strong>${dg_r4.top1.toFixed(1)}%</strong>（パッチMaxSim <strong>${dp_r4.top1.toFixed(1)}%</strong>）へと2.4倍向上しました。1次検索は <strong>SigLIP 1（${s1_r4.top1.toFixed(1)}%）</strong>・<strong>SigLIP 2（${s2_r4.top1.toFixed(1)}%）</strong> が依然優位であり、Lab色度＋DINOv2パッチ統合により <strong>Top-1 ${vecBest.top1.toFixed(1)}% / Top-5 ${vecBest.top5.toFixed(1)}%</strong>（P-Step 4単体 Top-1 ${pb.ablation_runner[4].top1.toFixed(1)}%）を達成しました。`;
  }
  if (fmtMan && fmtRun && vlm) {
    const prMan = vlm.pro_manual;
    const flMan = vlm.flash_manual;
    document.getElementById("ptk-3").innerHTML =
      `実写ランナー部品表はベクトル単独 <strong>${fmtRun.top1.toFixed(1)}%</strong>（Top-5 ${fmtRun.top5.toFixed(1)}%${fmtComb ? `／複合登録 Top-5 ${fmtComb.top5.toFixed(1)}%` : ""}）→ 2段階VLM照合 <strong>85.0%</strong>（適合率 Flash ${vlm.flash_runner.strict_summary.strict_precision}% / Pro ${vlm.pro_runner.strict_summary.strict_precision}%・未登録 <strong>20/20 棄却</strong>）を達成しました。モノクロ説明書線画のベクトル検索は Top-5 捕捉率 <strong>${fmtMan.top5.toFixed(1)}%</strong> が律速となり全体 <strong>${prMan.top1.toFixed(1)}%</strong> に留まりますが、Top-5 捕捉済み部品に対する VLM 正答率は <strong>Pro ${prMan.cond_on_in5_acc}% / Flash ${flMan.cond_on_in5_acc}%</strong> と高水準です。`;
  }
  if (vlm && vlm.whole_sheet_comparison) {
    const wsRows = vlm.whole_sheet_comparison.rows;
    const wsFlRun = wsRows.find((r) => r.method.includes("実写ランナー3枚") && r.method.includes("Flash"));
    const wsProRun = wsRows.find((r) => r.method.includes("実写ランナー3枚") && r.method.includes("Pro"));
    const wsFlMan = wsRows.find((r) => r.method.includes("説明書パーツリスト全体") && r.method.includes("Flash"));
    const wsProMan = wsRows.find((r) => r.method.includes("説明書パーツリスト全体") && r.method.includes("Pro"));
    const ws2sFl = wsRows.find((r) => r.method.includes("部品単位") && r.method.includes("Flash"));
    document.getElementById("ptk-4").innerHTML =
      `h191 全20部品での比較では、実写ランナー3枚一括入力は <strong>Flash ${wsFlRun ? wsFlRun.top1.toFixed(1) : "--"}% / Pro ${wsProRun ? wsProRun.top1.toFixed(1) : "--"}%</strong>（部品単位インデックス <strong>${ws2sFl ? ws2sFl.top1.toFixed(1) : "--"}%</strong> が大幅優位）と低迷した一方、型番既知かつ番号印字が明瞭な説明書1ページ図面の直接入力は <strong>Flash ${wsFlMan ? wsFlMan.top1.toFixed(1) : "--"}% / Pro ${wsProMan ? wsProMan.top1.toFixed(1) : "--"}%</strong> を記録し、線画のみ保有時の代替手法として有効と判明しました。`;
  }
  if (vecBest) {
    document.getElementById("ptk-5").innerHTML =
      `4製品80部品横断（ベクトル P-Step 5: <strong>${vecBest.top1.toFixed(1)}%</strong>）から、型番識別タブ（Tab 1）で製品を特定し探索範囲を当該製品の20部品へ限定すると、API費用 ¥0 のベクトル検索単独で <strong>Top-1 ${vecBest.within_kit_top1.toFixed(1)}% / Top-3 ${vecBest.within_kit_top3.toFixed(1)}%</strong> へ到達します。`;
  }
}

// --------------------------------------------------------------------------
// 8b. Tab 2 Section 02: Top Backbones & Rotation Invariance
// --------------------------------------------------------------------------
function renderPartsBackbones(pb) {
  const rows = [...pb.backbone_runner].sort((a, b) => b.top1 - a.top1);
  document.getElementById("p-backbone-bars").innerHTML = rows
    .map((r) => {
      const barCls = FAMILY_BAR_CLASS[r.family] || "";
      return `
      <div class="bar-row">
        <div class="bar-label" title="${esc(r.method)}">
          ${esc(r.method)}
          <small>${esc(r.family)} · 製品内 ${r.within_kit_top1.toFixed(1)}%</small>
        </div>
        <div class="bar-track">
          <div class="bar-fill-top5" style="width:${r.top5}%"></div>
          <div class="bar-fill-top1 ${barCls}" style="width:${r.top1}%"></div>
        </div>
        <div class="bar-val">${r.top1.toFixed(1)}% <span>/ ${r.top5.toFixed(0)}%</span></div>
      </div>`;
    })
    .join("");

  const bestT1 = Math.max(...rows.map((r) => r.top1));
  document.getElementById("p-backbone-tbody").innerHTML = rows
    .map((r) => {
      const pillCls = FAMILY_CLASS[r.family] || "";
      const isBest = r.top1 === bestT1;
      const t = r.tiers;
      return `
      <tr class="${isBest ? "highlight-row" : ""}">
        <td><strong>${esc(r.method)}</strong></td>
        <td><span class="family-pill ${pillCls}">${esc(r.family)}</span></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.mrr.toFixed(3)}</td>
        <td class="num"><strong>${r.within_kit_top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T1"].top1)}">${t["P-T1"].top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T2"].top1)}">${t["P-T2"].top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T3"].top1)}">${t["P-T3"].top1.toFixed(0)}%</span></td>
      </tr>`;
    })
    .join("");

  const s2_0 = pb.backbone_runner.find((b) => b.key === "siglip2_raw_0");
  const s2_4 = pb.backbone_runner.find((b) => b.key === "siglip2_rot4");
  const s1_0 = pb.backbone_runner.find((b) => b.key === "siglip1_raw_0");
  const s1_4 = pb.backbone_runner.find((b) => b.key === "siglip1_rot4");
  const d_0 = pb.backbone_runner.find((b) => b.key === "dinov2b_raw_0");
  const d_4 = pb.backbone_runner.find((b) => b.key === "dinov2b_rot4");
  const dp_4 = pb.backbone_runner.find((b) => b.key === "dinov2b_patch_rot4");

  if (s2_0 && s2_4 && d_0 && d_4 && dp_4) {
    document.getElementById("p-backbone-insight").innerHTML =
      `<strong>検証結果の要点（回転不変性の寄与とモデル特性）：</strong>` +
      `<ul class="short-list">` +
      `<li>全3モデルで「BBoxクロップ＋4方向回転不変インデックス」が明確な改善をもたらしました（SigLIP 2: <strong>${s2_0.top1}% → ${s2_4.top1}%</strong> ${fmtDelta(s2_4.top1 - s2_0.top1, 1)}、SigLIP 1: <strong>${s1_0.top1}% → ${s1_4.top1}%</strong> ${fmtDelta(s1_4.top1 - s1_0.top1, 1)}、DINOv2 Global: <strong>${d_0.top1}% → ${d_4.top1}%</strong> ${fmtDelta(d_4.top1 - d_0.top1, 1)}）。</li>` +
      `<li>DINOv2 は完成品（22.0%）と比較して剛体部品では <strong>${d_4.top1}%</strong>（前景パッチMaxSim <strong>${dp_4.top1}%</strong>）へ約2.4倍向上した一方、ランナー枠（ゲート）の直線ノイズを含む1次検索では依然として <strong>SigLIP 1（${s1_4.top1}%・Top-5 ${s1_4.top5}%）</strong> と <strong>SigLIP 2（${s2_4.top1}%）</strong> の Vision-Language 2系統が優位であり、DINOv2 は上位12候補の局所パッチ再評価（Top-5 捕捉率 95.0%）に限定適用する構成が最適と確認されました。</li>` +
      `</ul>`;
  }
}

// --------------------------------------------------------------------------
// 8c. Tab 2 Section 03: 6-Stage Ablation + Full 80x3 Tier + Category Analysis
// --------------------------------------------------------------------------
function renderPartsAblation(pb) {
  const steps = pb.ablation_runner;
  const W = 940, H = 310, padL = 52, padR = 26, padT = 28, padB = 64;
  const n = steps.length;
  const colW = (W - padL - padR) / n;
  const yOf = (v) => H - padB - (v / 100) * (H - padT - padB);

  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });

  const t3Pts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.top3).toFixed(1)}`).join(" ");
  const wkPts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.within_kit_top1).toFixed(1)}`).join(" ");

  const bars = steps
    .map((s, i) => {
      const cx = padL + i * colW + colW / 2;
      const bw = Math.min(64, colW * 0.50);
      const y1 = yOf(s.top1);
      const h1 = H - padB - y1;
      const isLast = i === n - 1;
      const isFirst = i === 0;
      const fill = isLast ? "#0f766e" : isFirst ? "#64748b" : "#1d4ed8";
      const delta = i > 0 ? s.top1 - steps[i - 1].top1 : 0;
      const dTxt = i === 0 ? "基準" : `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;
      const [l1, l2] = (s.short_label || `${s.step}\n`).split("\n");
      return `
      <g>
        <rect x="${(cx - bw / 2).toFixed(1)}" y="${y1.toFixed(1)}" width="${bw.toFixed(1)}" height="${h1.toFixed(1)}" rx="3" fill="${fill}" opacity="${isLast ? 1 : 0.88}"/>
        <text x="${cx.toFixed(1)}" y="${(y1 - 6).toFixed(1)}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${s.top1.toFixed(1)}%</text>
        <text x="${cx.toFixed(1)}" y="${(y1 + 17).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#ffffff" font-family="IBM Plex Mono">${dTxt}</text>
        <text x="${cx.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${esc(l1)}</text>
        <text x="${cx.toFixed(1)}" y="${H - padB + 35}" text-anchor="middle" font-size="10.5" fill="#5b6673">${esc(l2 || "")}</text>
      </g>`;
    })
    .join("");

  const t3Dots = steps
    .map((s, i) => `<circle cx="${(padL + i * colW + colW / 2).toFixed(1)}" cy="${yOf(s.top3).toFixed(1)}" r="4" fill="#0f766e" stroke="#fff" stroke-width="1.5"/>`)
    .join("");
  const wkDots = steps
    .map((s, i) => `<circle cx="${(padL + i * colW + colW / 2).toFixed(1)}" cy="${yOf(s.within_kit_top1).toFixed(1)}" r="3.6" fill="#b45309" stroke="#fff" stroke-width="1.4"/>`)
    .join("");

  document.getElementById("p-ablation-chart-wrap").innerHTML = `
    <div class="legend-row">
      <span><i class="legend-dot" style="background:#1d4ed8"></i>棒グラフ：製品横断80部品 Top-1（バー内は前段比）</span>
      <span><i class="legend-dot" style="background:#0f766e"></i>破線：横断 Top-3 ／ 最終推奨（P-Step 5）</span>
      <span><i class="legend-dot" style="background:#b45309"></i>点線：型番既知・製品内20部品 Top-1</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="部品識別6段階累積アブレーション精度推移">
      ${grid}
      ${bars}
      <polyline points="${t3Pts}" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3"/>
      <polyline points="${wkPts}" fill="none" stroke="#b45309" stroke-width="1.8" stroke-dasharray="2,3"/>
      ${t3Dots}
      ${wkDots}
    </svg>`;

  document.getElementById("p-ablation-tbody").innerHTML = steps
    .map((s, i) => {
      const d = i === 0 ? null : s.top1 - steps[i - 1].top1;
      const dHtml = d === null ? `<span style="color:var(--ink-muted)">—</span>` : fmtDelta(d, 1);
      const isLast = i === steps.length - 1;
      return `
      <tr class="${isLast ? "highlight-row" : ""}">
        <td class="num" style="white-space:nowrap;"><strong>${esc(s.step)}</strong></td>
        <td><strong>${esc(s.method)}</strong><div style="font-size:0.75rem;color:var(--ink-muted)">${esc(s.desc)}</div></td>
        <td class="num"><strong>${s.top1.toFixed(1)}%</strong></td>
        <td class="num">${dHtml}</td>
        <td class="num">${s.top3.toFixed(1)}%</td>
        <td class="num">${s.top5.toFixed(1)}%</td>
        <td class="num"><strong>${s.within_kit_top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T1"].top1)}">${s.tiers["P-T1"].top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T2"].top1)}">${s.tiers["P-T2"].top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T3"].top1)}">${s.tiers["P-T3"].top1.toFixed(0)}%</span></td>
      </tr>`;
    })
    .join("");

  // Full 80-part x 3-Tier table (240 queries)
  const ft = pb.full_tier_runner;
  const ftKeys = ["P-T1", "P-T2", "P-T3"];
  const ftNames = {
    "P-T1": "P-T1：基準単体（白地・向き変化）",
    "P-T2": "P-T2：任意回転（±25°〜165°）＋照明変化",
    "P-T3": "P-T3：実環境作業台（マット・木目・影）",
  };
  document.getElementById("p-full-tier-wrap").innerHTML = `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead>
          <tr>
            <th>評価環境ティア（同一全80部品）</th>
            <th class="num">横断 Top-1</th>
            <th class="num">横断 Top-3</th>
            <th class="num">横断 Top-5</th>
            <th class="num">製品内 Top-1</th>
          </tr>
        </thead>
        <tbody>
          ${ftKeys
            .map((k) => {
              const d = ft[k];
              return `
              <tr>
                <td><strong>${ftNames[k]}</strong></td>
                <td class="num"><span class="heat-cell" style="${heatStyle(d.top1)}">${d.top1.toFixed(1)}%</span></td>
                <td class="num">${d.top3.toFixed(1)}%</td>
                <td class="num">${d.top5.toFixed(1)}%</td>
                <td class="num"><strong>${d.within_kit_top1.toFixed(1)}%</strong></td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;

  // Category Breakdown table (P-Step 5)
  const last = steps[steps.length - 1];
  const catOrder = ["armor_color", "armor_white", "frame_gray", "weapon_equip"];
  document.getElementById("p-category-wrap").innerHTML = `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead>
          <tr>
            <th>部品カテゴリ（各20部品）</th>
            <th class="num">横断 Top-1</th>
            <th class="num">横断 Top-3</th>
            <th class="num">横断 Top-5</th>
            <th class="num">MRR</th>
          </tr>
        </thead>
        <tbody>
          ${catOrder
            .map((ck) => {
              const d = last.categories[ck];
              return `
              <tr>
                <td><strong>${PART_CAT_LABELS[ck]}</strong></td>
                <td class="num"><span class="heat-cell" style="${heatStyle(d.top1)}">${d.top1.toFixed(1)}%</span></td>
                <td class="num">${d.top3.toFixed(1)}%</td>
                <td class="num">${d.top5.toFixed(1)}%</td>
                <td class="num">${d.mrr.toFixed(3)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;
}

// --------------------------------------------------------------------------
// 8d. Tab 2 Section 04: Catalog Formats (Runner vs Manual Line-Art vs Combined)
// --------------------------------------------------------------------------
function renderPartsFormats(pb) {
  const rows = pb.catalog_formats;
  const bestT1 = Math.max(...rows.map((r) => r.top1));
  document.getElementById("p-formats-tbody").innerHTML = rows
    .map((r) => {
      const c = r.categories;
      const isBest = r.top1 === bestT1;
      return `
      <tr class="${isBest ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num"><strong>${r.within_kit_top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.armor_color.top1)}">${c.armor_color.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.armor_white.top1)}">${c.armor_white.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.frame_gray.top1)}">${c.frame_gray.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.weapon_equip.top1)}">${c.weapon_equip.top1.toFixed(0)}%</span></td>
      </tr>`;
    })
    .join("");

  const rP5 = rows.find((r) => r.key === "runner_p5");
  const mP5 = rows.find((r) => r.key === "manual_p5");
  const cP5 = rows.find((r) => r.key === "combined_p5");
  if (rP5 && mP5 && cP5) {
    document.getElementById("p-formats-verdict").innerHTML =
      `<strong>登録形式の評価所見：</strong>実写ランナー部品表（<strong>${rP5.top1.toFixed(1)}%</strong>・Top-5 <strong>${rP5.top5.toFixed(1)}%</strong>）は、色彩・表面質感・陰影構造が保持されるため、モノクロ説明書パーツリスト線画（<strong>${mP5.top1.toFixed(1)}%</strong>・Top-5 <strong>${mP5.top5.toFixed(1)}%</strong>）に対してベクトル検索単体で <strong>+${(rP5.top1 - mP5.top1).toFixed(1)}pt</strong> の明確な優位性を示しました。` +
      `また実写と線画を複合登録した場合（<strong>${cP5.top1.toFixed(1)}%</strong>・製品内 <strong>${cP5.within_kit_top1.toFixed(1)}%</strong>）は、双方の幾何形状特徴が補完的に作用します。説明書線画のみを保有する運用では、次節（Section 05）で検証する <strong>VLM 2段階照合</strong>との併用が不可欠です。`;
  }
}

// --------------------------------------------------------------------------
// 8e. Tab 2 Section 05: Gemini VLM Blind Benchmarks & Whole-Sheet Comparison
// --------------------------------------------------------------------------
function renderPartsVlm(pb) {
  const vlm = pb.vlm_benchmark;
  if (!vlm) return;
  const rows = vlm.rows;
  const vecRow = rows.find((r) => r.key === "p5_vec_runner");
  const prCond = rows.find((r) => r.key === "pro_runner_cond");
  const flCond = rows.find((r) => r.key === "flash_runner_cond");
  const prAdap = rows.find((r) => r.key === "pro_runner_adaptive");
  const flAdap = rows.find((r) => r.key === "flash_runner_adaptive");
  const prMan = rows.find((r) => r.key === "pro_manual_all");
  const flMan = rows.find((r) => r.key === "flash_manual_all");
  const fmtMan = pb.catalog_formats.find((f) => f.key === "manual_p5");

  const bestPro = prAdap && prCond && prAdap.top1 >= prCond.top1 ? prAdap : prCond;
  const bestFl = flAdap && flCond && flAdap.top1 >= flCond.top1 ? flAdap : flCond;

  if (bestPro && vecRow) {
    const d = bestPro.top1 - vecRow.top1;
    document.getElementById("pvlm-kpi-pro").innerHTML =
      `${bestPro.top1.toFixed(1)}% ${fmtDelta(d, 1)}`;
    document.getElementById("pvlm-kpi-pro-sub").textContent =
      `条件付き対象率 ${vlm.call_rate_pct}% ／ 未知 AUROC ${bestPro.open_set_auroc.toFixed(3)} ／ 約¥${Math.round(bestPro.cost_1k_jpy_std).toLocaleString()}/1k件`;
  }
  if (bestFl && vecRow) {
    const d = bestFl.top1 - vecRow.top1;
    document.getElementById("pvlm-kpi-flash").innerHTML =
      `${bestFl.top1.toFixed(1)}% ${fmtDelta(d, 1)}`;
    document.getElementById("pvlm-kpi-flash-sub").textContent =
      `約¥${Math.round(bestFl.cost_1k_jpy_std).toLocaleString()}/1,000件（思考OFF時 約¥${Math.round(bestFl.cost_1k_jpy_opt)}）`;
  }
  if (prMan && fmtMan) {
    const d = prMan.top1 - fmtMan.top1;
    document.getElementById("pvlm-kpi-manual").innerHTML =
      `${prMan.top1.toFixed(1)}% ${fmtDelta(d, 1)}`;
    document.getElementById("pvlm-kpi-manual-sub").textContent =
      `線画ベクトル単体 ${fmtMan.top1.toFixed(1)}% → Flash ${flMan ? flMan.top1.toFixed(1) : "--"}% / Pro ${prMan.top1.toFixed(1)}%（Top-5上限 ${fmtMan.top5.toFixed(1)}%）`;
  }
  if (vlm.whole_sheet_comparison) {
    const wsRows = vlm.whole_sheet_comparison.rows;
    const wsBestWhole = Math.max(...wsRows.filter((r) => r.method.includes("直接入力")).map((r) => r.top1));
    const wsBest2s = Math.max(...wsRows.filter((r) => r.method.includes("部品単位")).map((r) => r.top1));
    document.getElementById("pvlm-kpi-whole").textContent = `${wsBestWhole.toFixed(1)}%`;
    document.getElementById("pvlm-kpi-whole-sub").textContent =
      `シート一括直接入力の最高値（部品単位2段階照合では ${wsBest2s.toFixed(1)}%）`;
  }

  document.getElementById("p-vlm-tbody").innerHTML = rows
    .map((r) => {
      const t = r.tiers;
      const c = r.categories;
      const isRec = r.key === "pro_runner_cond" || r.key === "flash_runner_cond" || r.key === "pro_runner_adaptive" || r.key === "flash_runner_adaptive";
      const aucTxt = r.open_set_auroc != null ? `<strong>${r.open_set_auroc.toFixed(3)}</strong>` : `<span style="color:var(--ink-muted)">—</span>`;
      const tokTxt = r.in_tokens > 0
        ? `${r.in_tokens.toLocaleString()} / ${r.out_tokens.toLocaleString()}`
        : `<span style="color:var(--ink-muted)">0 (自社)</span>`;
      const costTxt = r.cost_1k_jpy_std > 0
        ? `<strong>¥${Math.round(r.cost_1k_jpy_std).toLocaleString()}</strong><div style="font-size:0.68rem;color:var(--ink-muted)">最適化: ¥${Math.round(r.cost_1k_jpy_opt).toLocaleString()}</div>`
        : `<strong>¥0</strong><div style="font-size:0.68rem;color:var(--ink-muted)">自社推論のみ</div>`;
      const pillCls = r.mode.includes("条件") || r.mode.includes("適応") ? "vl" : r.mode.includes("線画") ? "cnn" : r.mode.includes("ベクトル") ? "ssl" : "";
      const latParts = r.latency_note.split("（");
      const latHtml = latParts.length > 1
        ? `<strong>${esc(latParts[0])}</strong><div style="font-size:0.68rem;color:var(--ink-muted)">（${esc(latParts.slice(1).join("（"))}</div>`
        : esc(r.latency_note);
      return `
      <tr class="${isRec ? "highlight-row" : ""}">
        <td>
          <span class="family-pill ${pillCls}" style="margin-bottom:3px;display:inline-block;">${esc(r.mode)}</span><br>
          <strong>${esc(r.name)}</strong>
          <div style="font-size:0.69rem;color:var(--ink-muted)">${esc(r.opt_note)}</div>
        </td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T1"])}">${t["P-T1"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T2"])}">${t["P-T2"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T3"])}">${t["P-T3"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.armor_white)}">${c.armor_white.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.frame_gray)}">${c.frame_gray.toFixed(0)}%</span></td>
        <td class="num">${aucTxt}</td>
        <td class="num">${latHtml}</td>
        <td class="num">${tokTxt}</td>
        <td class="num">${costTxt}</td>
      </tr>`;
    })
    .join("");

  // Whole-sheet direct vs part-cropped table
  if (vlm.whole_sheet_comparison) {
    const ws = vlm.whole_sheet_comparison.rows;
    document.getElementById("p-whole-tbody").innerHTML = ws
      .map((r) => {
        const isCrop = r.method.includes("部品単位");
        return `
        <tr class="${isCrop ? "highlight-row" : ""}">
          <td>
            <strong>${esc(r.method)}</strong>
            <div style="font-size:0.69rem;color:var(--ink-muted)">${esc(r.scope)}</div>
          </td>
          <td class="num"><span class="heat-cell" style="${heatStyle(r.top1)}">${r.top1.toFixed(1)}%</span></td>
          <td class="num">${r.runner_acc.toFixed(1)}%</td>
          <td class="num">${r.in_tokens > 0 ? r.in_tokens.toLocaleString() : "0"}</td>
          <td class="num">${r.cost_1k_jpy > 0 ? `¥${Math.round(r.cost_1k_jpy).toLocaleString()}` : "¥0"}</td>
        </tr>`;
      })
      .join("");

    const wsFlMan = ws.find((r) => r.method.includes("説明書パーツリスト全体") && r.method.includes("Flash"));
    const wsProMan = ws.find((r) => r.method.includes("説明書パーツリスト全体") && r.method.includes("Pro"));
    const wsFlRun = ws.find((r) => r.method.includes("実写ランナー3枚") && r.method.includes("Flash"));
    const wsProRun = ws.find((r) => r.method.includes("実写ランナー3枚") && r.method.includes("Pro"));
    const cropVec = ws.find((r) => r.method.includes("ベクトル検索単独"));
    const cropFl = ws.find((r) => r.method.includes("部品単位") && r.method.includes("Flash"));
    document.getElementById("p-whole-verdict").innerHTML =
      `<strong>実測による重要な対照結果：</strong>実写ランナー3枚を未分割で直接 VLM に入力すると刻印番号の視認困難とトークン増大（2,130 tok）により <strong>Flash ${wsFlRun ? wsFlRun.top1.toFixed(1) : "--"}% / Pro ${wsProRun ? wsProRun.top1.toFixed(1) : "--"}%</strong> へ大きく低下し、部品単位切り出し（ベクトル単独 <strong>${cropVec ? cropVec.top1.toFixed(1) : "--"}%</strong>・2段階照合 <strong>${cropFl ? cropFl.top1.toFixed(1) : "--"}%</strong>）が明確に優位でした。一方、型番既知かつ番号印字が鮮明な<strong>説明書1ページ図面</strong>に限り、埋め込み検索のクロスドメイン障壁を回避できるため <strong>Flash ${wsFlMan ? wsFlMan.top1.toFixed(1) : "--"}% / Pro ${wsProMan ? wsProMan.top1.toFixed(1) : "--"}%</strong> の実用精度が得られました。`;
  }

  // Adaptive contour P-T3 direct comparison + overall VLM verdict
  const flT3 = vlm.flash_runner?.t3_direct;
  const prT3 = vlm.pro_runner?.t3_direct;
  const flSt = vlm.flash_runner?.strict_summary;
  const prSt = vlm.pro_runner?.strict_summary;
  document.getElementById("p-vlm-verdict").innerHTML =
    `<strong>部品識別における VLM 2段階照合の結論：</strong>` +
    `<ul class="short-list">` +
    `<li><strong>低マージン条件付き照合（対象率 ${vlm.call_rate_pct}%）の有効性と超高適合率</strong>：P-Step 5 のベクトル検索単独（${vecRow.top1.toFixed(1)}%）に対し、低マージン候補のみを 2段階照合へ転送することで <strong>Flash ${flCond.top1.toFixed(1)}%（約¥${Math.round(flCond.cost_1k_jpy_std)}/1k件・思考OFF時 約¥${Math.round(flCond.cost_1k_jpy_opt)}） / Pro ${prCond.top1.toFixed(1)}%</strong> へ到達しました。VLM が候補 A〜E を採択した際の厳密適合率は <strong>Pro ${prSt ? prSt.strict_precision : "--"}%（誤採択 ${prSt ? prSt.strict_wrong : 0}件）・Flash ${flSt ? flSt.strict_precision : "--"}%（誤採択 ${flSt ? flSt.strict_wrong : 0}件）</strong>、未登録部品は <strong>Flash / Pro 双方とも 20/20件（100%）直接棄却（AUROC Flash ${pb.open_set.gemini_flash_pc.auroc.toFixed(3)} / Pro ${pb.open_set.gemini_pro_pc.auroc.toFixed(3)}）</strong> を達成しています。</li>` +
    (flT3 && prT3
      ? `<li><strong>実環境作業台（P-T3・登録${flT3.n_known}件＋未登録${flT3.n_unk}件）への赤輪郭線付与</strong>：Pro では単体厳密正答率が <strong>${prT3.raw_top1}% → ${prT3.contour_top1}%（+3.8pt）</strong>・AUROC <strong>0.946 → 0.949</strong> へ改善した一方、Flash では作業台上の単体部品は原画像でも視認性が高いため原画像 <strong>${flT3.raw_top1}%</strong> に対し輪郭線 <strong>${flT3.contour_top1}%</strong>（AUROC <strong>0.961 → 0.962</strong>）と拮抗しました。完成品（雑多な部屋背景）ほど大きな輪郭線効果は出ないため、部品識別では <strong>Flash 原画像条件付き照合（85.0%・P-T3 84.6%）</strong> を標準推奨とします。</li>`
      : "") +
    `<li><strong>説明書線画カタログのクロスドメイン分析</strong>：モノクロ線画の Top-5 候補内に正解が含まれる場合、VLM は <strong>Pro ${vlm.pro_manual?.cond_on_in5_acc ?? "--"}% / Flash ${vlm.flash_manual?.cond_on_in5_acc ?? "--"}%</strong> の高確率で正しく特定できます（全体精度は1次ベクトル Top-5 捕捉率 ${fmtMan ? fmtMan.top5.toFixed(1) : "--"}% に律速され ${prMan ? prMan.top1.toFixed(1) : "--"}%）。線画のみを保有する製品では、Tab 1 型番特定後に1ページ図面を直接照合する構成（Flash 75.0%）が有効です。</li>` +
    `</ul>`;
}

// --------------------------------------------------------------------------
// 8f. Tab 2 Section 06: Error Analysis & Case Studies
// --------------------------------------------------------------------------
function renderPartsErrors(pb) {
  const best = pb.ablation_runner[pb.ablation_runner.length - 1];
  const rescued = pb.parts.filter((p) => p.status === "rescued");
  const stillHard = pb.parts.filter((p) => !p.p5_hit1);
  const top5Saved = stillHard.filter((p) => p.p5_hit5).length;

  document.getElementById("perr-rescued").textContent = `${rescued.length} 件`;
  document.getElementById("perr-remaining").textContent = `${stillHard.length} 件`;
  document.getElementById("perr-remaining-sub").textContent =
    `うち ${top5Saved} 件は Top-5 候補内に正解を捕捉済み（VLM再照合で救済対象）`;
  document.getElementById("perr-crosskit").textContent = `${best.wrong_kit_err} 件`;
  document.getElementById("perr-samekit").textContent = `${best.same_kit_wrong_part} 件`;

  document.querySelectorAll("[data-pcase-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-pcase-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      currentPartCaseTab = btn.dataset.pcaseTab;
      renderPartsCaseCards(pb);
    });
  });

  renderPartsCaseCards(pb);
}

function renderPartsCaseCards(pb) {
  const grid = document.getElementById("p-case-study-grid");
  const list = currentPartCaseTab === "rescued"
    ? [...pb.parts.filter((p) => p.status === "rescued")].sort((a, b) => b.p0_rank - a.p0_rank).slice(0, 6)
    : pb.parts.filter((p) => !p.p5_hit1).slice(0, 12);

  if (list.length === 0) {
    grid.innerHTML = `<div class="callout good">該当するエラー事例は0件です（全件1位正解）。</div>`;
    return;
  }

  grid.innerHTML = list
    .map((p) => {
      if (currentPartCaseTab === "rescued") {
        const w = p.p0_pred;
        return `
        <article class="case-card" onclick="openPartModal('${p.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div>
              <div class="case-sub">${p.id} · ${esc(partKitShort(p))} · ${esc(p.part_code)} · ${PART_TIER_LABELS[p.primary_tier]}</div>
              <div class="case-title">${esc(p.name_jp)}</div>
            </div>
            <span class="badge rescued">救済済</span>
          </div>
          <div class="case-trio">
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="評価単体部品" loading="lazy">
              <span class="case-thumb-lbl">評価クエリ (${p.primary_tier})</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/runner/${w.id}.jpg`)}" alt="P-Step0誤認" loading="lazy">
              <span class="case-thumb-lbl ng">P0誤認: ${esc(w.part_code)} ${esc(w.name_jp)}</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="P-Step5正解" loading="lazy">
              <span class="case-thumb-lbl ok">P5正解: ${esc(p.part_code)} (1位)</span>
            </div>
          </div>
          <div class="case-note">
            P-Step 0 は <strong>${p.p0_rank}位</strong>（誤認: ${esc(w.part_code)}） → 4方向回転・異モデル融合・パッチリランク（P-Step 5）で <strong>1位正解</strong>へ救済。
          </div>
        </article>`;
      } else {
        const pred = p.p5_top3[0];
        const tag = p.p5_same_kit_err
          ? `<span class="badge grade" style="background:var(--amber-soft);color:var(--amber)">同一製品内誤認</span>`
          : `<span class="badge fail">別製品誤認</span>`;
        const vlmNote = p.vlm_pro_hit
          ? "Gemini Pro 2段階照合で正解へ救済済。"
          : (p.p5_hit5 ? "Top-5候補内に捕捉済。" : "微小形状・低コントラストによりTop-5外。");
        return `
        <article class="case-card" onclick="openPartModal('${p.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div>
              <div class="case-sub">${p.id} · ${esc(partKitShort(p))} · ${esc(p.part_code)} · 横断 ${p.p5_rank}位 / 製品内 ${p.p5_within_rank}位</div>
              <div class="case-title">${esc(p.name_jp)}</div>
            </div>
            ${tag}
          </div>
          <div class="case-trio">
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="評価単体部品" loading="lazy">
              <span class="case-thumb-lbl">評価クエリ (${p.primary_tier})</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/runner/${pred.id}.jpg`)}" alt="P-Step5 1位予測" loading="lazy">
              <span class="case-thumb-lbl ng">1位誤認: ${esc(pred.part_code)} ${esc(pred.name_jp)}</span>
            </div>
            <div class="case-thumb">
              <img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="正解ランナー" loading="lazy">
              <span class="case-thumb-lbl ok">正解 (${p.p5_rank}位)</span>
            </div>
          </div>
          <div class="case-note">
            ${p.p5_same_kit_err ? "同一製品内の類似形状部品と僅差で入替わり。" : "別製品の同系色・同形状部品と接近（製品型番フィルタで回避可能）。"} ${vlmNote}
          </div>
        </article>`;
      }
    })
    .join("");
}

// --------------------------------------------------------------------------
// 8g. Tab 2 Section 07: Open-Set Unknown Parts ROC & Threshold Simulator
// --------------------------------------------------------------------------
function renderPartsOpenSet(pb) {
  const os = pb.open_set;
  const W = 480, H = 310, padL = 48, padR = 20, padT = 20, padB = 42;
  const xOf = (v) => padL + v * (W - padL - padR);
  const yOf = (v) => H - padB - v * (H - padT - padB);

  let grid = "";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const x = xOf(v), y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#edeae3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
    grid += `<text x="${x}" y="${H - padB + 16}" text-anchor="middle" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
  });

  const curves = [];
  if (os.gemini_pro_pc) {
    curves.push({ key: "gemini_pro_pc", label: `Gemini Pro 2段階 (AUC ${os.gemini_pro_pc.auroc.toFixed(3)})`, col: "#1d4ed8", w: 2.8, dash: "" });
  }
  if (os.gemini_flash_pc) {
    curves.push({ key: "gemini_flash_pc", label: `Gemini Flash 2段階 (AUC ${os.gemini_flash_pc.auroc.toFixed(3)})`, col: "#0f766e", w: 2.4, dash: "" });
  }
  curves.push(
    { key: "combined_conf", label: `ベクトル統合信頼度 (AUC ${os.combined_conf.auroc.toFixed(3)})`, col: "#b45309", w: 2.0, dash: "5,3" },
    { key: "margin_t1_t2", label: `ベクトル マージン (AUC ${os.margin_t1_t2.auroc.toFixed(3)})`, col: "#64748b", w: 1.5, dash: "3,3" },
    { key: "raw_top1", label: `ベクトル Raw Top-1 (AUC ${os.raw_top1.auroc.toFixed(3)})`, col: "#94a3b8", w: 1.4, dash: "2,3" }
  );

  const paths = curves
    .map((c) => {
      const pts = os[c.key].roc.map((p) => `${xOf(p.fpr).toFixed(1)},${yOf(p.tpr).toFixed(1)}`).join(" ");
      return `<polyline points="${pts}" fill="none" stroke="${c.col}" stroke-width="${c.w}" ${c.dash ? `stroke-dasharray="${c.dash}"` : ""}/>`;
    })
    .join("");

  document.getElementById("p-roc-svg-wrap").innerHTML = `
    <div class="legend-row">
      ${curves.map((c) => `<span><i class="legend-dot" style="background:${c.col}"></i>${c.label}</span>`).join("")}
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="未登録部品検知ROC曲線">
      ${grid}
      <line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(1)}" y2="${yOf(1)}" stroke="#cbd5e1" stroke-dasharray="4,4"/>
      ${paths}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10.5" fill="#5b6673">未登録部品の誤受容率 (FPR) ／ 縦軸：登録済み部品の正受容率 (TPR)</text>
    </svg>`;

  document.getElementById("p-openset-note").innerHTML =
    `<strong>難易度別の分離性能：</strong><ul class="short-list">` +
    `<li><strong>ベクトル検索単独</strong>：独立機体未知 <strong>${os.combined_conf.easy_unk_auroc.toFixed(3)}</strong> ／ 高難度近似未知（RG異グレード・緑ザク） <strong>${os.combined_conf.hard_unk_auroc.toFixed(3)}</strong></li>` +
    (os.gemini_pro_pc && os.gemini_flash_pc
      ? `<li><strong>Gemini 2段階照合</strong>：Pro で独立未知 <strong>${os.gemini_pro_pc.easy_unk_auroc.toFixed(3)}</strong>・近似未知 <strong>${os.gemini_pro_pc.hard_unk_auroc.toFixed(3)}</strong>（直接棄却 ${os.gemini_pro_pc.direct_unk_rejected}/20）／ Flash 全体 <strong>${os.gemini_flash_pc.auroc.toFixed(3)}</strong>（直接棄却 ${os.gemini_flash_pc.direct_unk_rejected}/20）</li>`
      : "") +
    `</ul>`;

  // Update simulator tab labels with actual AUROC
  document.querySelectorAll("[data-psim-mode]").forEach((btn) => {
    const m = btn.dataset.psimMode;
    if (os[m]) {
      const baseLbl = m === "gemini_pro_pc" ? "Gemini Pro 2段階" : (m === "gemini_flash_pc" ? "Gemini Flash 2段階" : "ベクトル検索単独");
      btn.textContent = `${baseLbl} (AUC ${os[m].auroc.toFixed(3)})`;
    }
  });

  let simMode = os.gemini_pro_pc ? "gemini_pro_pc" : "combined_conf";
  const slider = document.getElementById("p-thr-slider");
  const thrLabel = document.getElementById("p-thr-label");
  const modeNames = {
    gemini_pro_pc: "Gemini Pro 確信度",
    gemini_flash_pc: "Gemini Flash 確信度",
    combined_conf: "ベクトル統合信頼度",
  };

  function configurePartSim() {
    const obj = os[simMode] || os.combined_conf;
    const allS = [...obj.known_scores, ...obj.unk_scores];
    const minS = Math.floor(Math.min(...allS) * 100) / 100;
    const maxS = Math.ceil(Math.max(...allS) * 100) / 100;
    slider.min = minS.toFixed(2);
    slider.max = maxS.toFixed(2);
    slider.value = Math.min(maxS, Math.max(minS, obj.best_thr)).toFixed(2);
    if (thrLabel) thrLabel.textContent = `判定閾値（${modeNames[simMode]}）:`;
    updatePartSim();
  }

  function updatePartSim() {
    const obj = os[simMode] || os.combined_conf;
    const kScores = obj.known_scores;
    const uScores = obj.unk_scores;
    const thr = parseFloat(slider.value);
    document.getElementById("p-thr-val").textContent = thr.toFixed(2);
    const tp = kScores.filter((s) => s >= thr).length;
    const fn = kScores.length - tp;
    const fp = uScores.filter((s) => s >= thr).length;
    const tn = uScores.length - fp;
    document.getElementById("psim-tpr").textContent = `${((tp / kScores.length) * 100).toFixed(1)}%`;
    document.getElementById("psim-tnr").textContent = `${((tn / uScores.length) * 100).toFixed(1)}%`;
    document.getElementById("psim-fp").textContent = `${fp} / ${uScores.length}`;
    document.getElementById("psim-fn").textContent = `${fn} / ${kScores.length}`;
  }

  slider.addEventListener("input", updatePartSim);
  document.querySelectorAll("[data-psim-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-psim-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      simMode = btn.dataset.psimMode;
      configurePartSim();
    });
  });
  configurePartSim();

  // Unknown parts table
  const unkSorted = [...pb.unknowns].sort((a, b) => b.top1_score - a.top1_score);
  document.getElementById("p-unknown-tbody").innerHTML = unkSorted
    .map((u) => {
      const diffBadge = u.difficulty === "HARD_UNK"
        ? `<span class="badge grade" style="background:var(--vermilion-soft);color:var(--vermilion)">高難度近似</span>`
        : `<span class="badge grade">独立機体</span>`;
      return `
      <tr>
        <td class="num">${esc(u.id)}</td>
        <td>
          <div style="display:flex;align-items:center;gap:9px;">
            <img src="${assetUrl(`assets/parts/unknown/${u.id}.jpg`)}" alt="${esc(u.name_jp)}" style="width:40px;height:40px;object-fit:contain;background:#f4f3ef;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <div>
              <strong>${esc(u.name_jp)}</strong>
              <div style="font-size:0.72rem;color:var(--ink-muted)">${esc(u.kit_name)}（${u.primary_tier}）</div>
            </div>
          </div>
        </td>
        <td>${diffBadge}</td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;">
            <img src="${assetUrl(`assets/parts/runner/${u.closest_part_id}.jpg`)}" alt="${esc(u.closest_part_name)}" style="width:36px;height:36px;object-fit:contain;background:#f4f3ef;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <div>
              <span><strong>${esc(u.closest_part_code)}</strong> ${esc(u.closest_part_name)}</span>
              <div style="font-size:0.71rem;color:var(--ink-muted)">${esc(u.closest_kit_name)} (${u.closest_part_id})</div>
            </div>
          </div>
        </td>
        <td class="num"><strong>${u.top1_score.toFixed(3)}</strong></td>
        <td class="num">${u.margin.toFixed(3)}</td>
      </tr>`;
    })
    .join("");
}

// --------------------------------------------------------------------------
// 8h. Tab 2 Section 08: Interactive 80-Part Explorer & Detail Modal
// --------------------------------------------------------------------------
function renderPartsExplorer(pb) {
  const searchEl = document.getElementById("pexp-search");
  const kitEl = document.getElementById("pexp-kit");
  const tierEl = document.getElementById("pexp-tier");
  const catEl = document.getElementById("pexp-cat");
  const statusEl = document.getElementById("pexp-status");

  function draw() {
    const q = searchEl.value.trim().toLowerCase();
    const kit = kitEl.value;
    const tier = tierEl.value;
    const cat = catEl.value;
    const st = statusEl.value;

    const filtered = pb.parts.filter((p) => {
      if (kit !== "ALL" && p.slug !== kit) return false;
      if (tier !== "ALL" && p.primary_tier !== tier) return false;
      if (cat !== "ALL" && p.category !== cat) return false;
      if (st === "rescued" && p.status !== "rescued") return false;
      if (st === "still_hard" && p.p5_hit1) return false;
      if (st === "both_ok" && p.status !== "both_ok") return false;
      if (q) {
        const hay = `${p.id} ${p.part_code} ${p.name_jp} ${p.kit_name} ${p.kit_short} ${p.category}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    document.getElementById("pexp-count").textContent = `${filtered.length} / ${pb.parts.length} 件`;
    document.getElementById("part-grid").innerHTML = filtered
      .map((p) => {
        let bHtml = `<span class="badge ok">P5 ○</span>`;
        if (p.status === "rescued") bHtml = `<span class="badge rescued">救済 ○</span>`;
        else if (!p.p5_hit1) bHtml = `<span class="badge fail">P5 ${p.p5_rank}位</span>`;
        return `
        <article class="kit-card" onclick="openPartModal('${p.id}')">
          <div class="part-card-trio">
            <img src="${assetUrl(`assets/parts/manual/${p.id}.jpg`)}" alt="${esc(p.part_code)} 説明書線画" loading="lazy">
            <img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="${esc(p.part_code)} 実写ランナー" loading="lazy">
            <img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="${esc(p.part_code)} 評価単体部品" loading="lazy">
          </div>
          <div class="kit-card-body">
            <div class="kit-badges">
              <span class="badge grade">${esc(p.id)} · ${esc(p.part_code)}</span>
              ${bHtml}
            </div>
            <div class="kit-name">${esc(p.name_jp)}</div>
            <div class="kit-meta-row">
              <span>${esc(partKitShort(p))} · ${p.primary_tier}</span>
              <span>P0:${p.p0_rank}位 → P5:${p.p5_rank}位</span>
            </div>
          </div>
        </article>`;
      })
      .join("");
  }

  [searchEl, kitEl, tierEl, catEl, statusEl].filter(Boolean).forEach((el) => el.addEventListener("input", draw));
  draw();
}

window.openPartModal = function (pid) {
  const pb = DATA && DATA.parts_benchmark;
  if (!pb) return;
  const p = pb.parts.find((x) => x.id === pid);
  if (!p) return;

  document.getElementById("pmodal-sub").textContent =
    `${p.id} · 部品番号 ${p.part_code} · ${p.kit_name} · ${PART_CAT_LABELS[p.category]} · ${PART_TIER_LABELS[p.primary_tier]}`;
  document.getElementById("pmodal-title").textContent = `${p.part_code}：${p.name_jp}`;
  document.getElementById("pmodal-manual-img").src = assetUrl(`assets/parts/manual/${p.id}.jpg`);
  document.getElementById("pmodal-runner-img").src = assetUrl(`assets/parts/runner/${p.id}.jpg`);
  document.getElementById("pmodal-query-img").src = assetUrl(`assets/parts/query/${p.id}.jpg`);
  document.getElementById("pmodal-query-cap").textContent = `評価クエリ（${PART_TIER_LABELS[p.primary_tier]}）`;

  const vlmBadge = p.vlm_pro_hit !== undefined
    ? `<span><strong>Gemini Pro 2段階:</strong> <span class="num" style="color:${p.vlm_pro_hit ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${p.vlm_pro_hit ? "正解" : "誤認"}</span></span>` +
      `<span><strong>Gemini Flash 2段階:</strong> <span class="num" style="color:${p.vlm_flash_hit ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${p.vlm_flash_hit ? "正解" : "誤認"}</span></span>`
    : "";

  document.getElementById("pmodal-comparison").innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:12px;padding:10px 12px;background:var(--surface-alt);border-radius:6px;">
      <span><strong>P-Step 0 (0°基準):</strong> 正解順位 <span class="num">${p.p0_rank}位</span></span>
      <span><strong>P-Step 5 (横断80部品):</strong> 正解順位 <span class="num" style="color:${p.p5_hit1 ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${p.p5_rank}位</span></span>
      <span><strong>製品内20部品:</strong> 正解順位 <span class="num">${p.p5_within_rank}位</span></span>
      <span><strong>説明書線画(ベクトル):</strong> 正解順位 <span class="num">${p.manual_rank}位</span></span>
      ${vlmBadge}
    </div>`;

  document.getElementById("pmodal-cands").innerHTML = p.p5_top3
    .map(
      (c, i) => `
    <div class="cand-row ${c.id === p.id ? "is-gt" : ""}">
      <div class="num" style="font-weight:700;text-align:center;">#${i + 1}</div>
      <img src="${assetUrl(`assets/parts/runner/${c.id}.jpg`)}" alt="${esc(c.name_jp)}" style="object-fit:contain;background:#f4f3ef;">
      <div>
        <div style="font-weight:700;font-size:0.86rem;">${esc(c.part_code)} ${esc(c.name_jp)} ${c.id === p.id ? '<span class="badge ok">正解</span>' : ""}</div>
        <div class="num" style="font-size:0.74rem;color:var(--ink-muted);">${c.id} · ${esc(c.kit_name)}</div>
      </div>
      <div class="num" style="text-align:right;font-weight:700;">${c.score.toFixed(3)}</div>
    </div>`
    )
    .join("");

  document.getElementById("part-modal").classList.add("open");
};

function setupPartModal() {
  const modal = document.getElementById("part-modal");
  if (!modal) return;
  document.getElementById("pmodal-close").addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") modal.classList.remove("open");
  });
}

// --------------------------------------------------------------------------
// 8i. Tab 1 Section 04-B: Model-ID Advanced Optimization (M-Opt 1..6)
// --------------------------------------------------------------------------
function renderModelAdvancedOpt() {
  const adv = DATA && DATA.advanced_opt;
  if (!adv) return;

  const opt1 = adv.mopt1_scaling || [];
  const opt2 = adv.mopt2_multiview || [];
  const opt345 = adv.mopt345_advanced || [];
  const vlmRows = adv.mopt6_vlm_rows || [];

  // KPI strip
  const txtVec = opt345.find((r) => r.key === "step8_txt_vec");
  const cslsVec = opt345.find((r) => r.key === "step8_csls_vec");
  const zsTxt = opt345.find((r) => r.key === "zeroshot_text_only");
  const moptVlmNew = vlmRows.filter((r) => r.key.includes("mv2_top5"));
  const bestVlm = moptVlmNew.length
    ? moptVlmNew.reduce((a, b) => (Math.max(b.always_top1, b.cond_top1) > Math.max(a.always_top1, a.cond_top1) ? b : a), moptVlmNew[0])
    : null;

  if (txtVec) {
    const el = document.getElementById("mopt-kpi-vecauc");
    if (el) el.innerHTML = `${txtVec.auroc.toFixed(3)} ${fmtDelta(txtVec.auroc - 0.723, 3)}`;
    const sub = document.getElementById("mopt-kpi-vecauc-sub");
    if (sub) sub.textContent = `Step 7 単独 0.723 → 大型4系統＋テキスト10%融合で大幅改善（Top-3 ${txtVec.top3.toFixed(1)}%）`;
  }
  if (cslsVec) {
    const el = document.getElementById("mopt-kpi-vec");
    if (el) el.textContent = `${cslsVec.top5.toFixed(1)}%`;
    const sub = document.getElementById("mopt-kpi-vec-sub");
    if (sub) sub.textContent = `Top-1 ${cslsVec.top1.toFixed(1)}%・近似57件 ${cslsVec.hard_group_top1.toFixed(1)}%・同MS異グレード誤認 ${cslsVec.same_ms_wrong_grade}件・T3 ${cslsVec.tiers.T3_wild_bg.toFixed(0)}%`;
  }
  if (zsTxt) {
    const el = document.getElementById("mopt-kpi-txt");
    if (el) el.textContent = `Top-5 ${zsTxt.top5.toFixed(1)}%`;
    const sub = document.getElementById("mopt-kpi-txt-sub");
    if (sub) sub.textContent = `SO400M-14 テキスト単体（Top-1 ${zsTxt.top1.toFixed(1)}%・Top-3 ${zsTxt.top3.toFixed(1)}%・クエリ追加推論 0ms）`;
  }
  if (bestVlm) {
    const pr = vlmRows.find((r) => r.key === "pro_mv2_top5") || bestVlm;
    const el = document.getElementById("mopt-kpi-vlm");
    if (el) el.innerHTML = `${pr.auroc.toFixed(3)} <span class="delta-badge">近似未知 ${(pr.hard_unk_auroc || 0).toFixed(3)}</span>`;
    const sub = document.getElementById("mopt-kpi-vlm-sub");
    if (sub) sub.textContent = `Pro 2視点シートの未知検知は最高値（19/20棄却）だが、10小画像分割による解像度低下でTop-1は ${pr.cond_top1.toFixed(1)}%（負の知見）`;
  }

  // M-Opt 1 table
  const tb1 = document.getElementById("mopt1-tbody");
  if (tb1) {
    const bestT1 = Math.max(...opt1.map((r) => r.top1));
    const bestAuc = Math.max(...opt1.map((r) => r.auroc || 0));
    tb1.innerHTML = opt1
      .map((r) => `
      <tr class="${r.top1 === bestT1 || r.auroc === bestAuc ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${r.same_ms_wrong_grade}件</td>
        <td class="num"><strong>${r.auroc != null ? r.auroc.toFixed(3) : "—"}</strong></td>
      </tr>`)
      .join("");
  }

  // M-Opt 2 table
  const tb2 = document.getElementById("mopt2-tbody");
  if (tb2) {
    const bestT1 = Math.max(...opt2.map((r) => r.top1));
    tb2.innerHTML = opt2
      .map((r) => `
      <tr class="${r.top1 === bestT1 ? "highlight-row" : ""}">
        <td><strong>${esc(r.label.replace(" [siglip2_base]", ""))}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${r.tiers.T3_wild_bg.toFixed(0)}% / ${r.tiers.T4_hard_deg.toFixed(0)}%</td>
        <td class="num">${r.auroc != null ? r.auroc.toFixed(3) : "—"}</td>
      </tr>`)
      .join("");
  }

  // M-Opt 3/4/5 table
  const tb345 = document.getElementById("mopt345-tbody");
  if (tb345) {
    tb345.innerHTML = opt345
      .map((r) => {
        const hi = r.key === "step8_csls_vec" || r.key === "step8_txt_vec" || r.key === "pure_csls_no_center";
        const isNeg = r.key === "mean_center_only" || r.key === "ens5_plus_grade_text";
        return `
        <tr class="${hi ? "highlight-row" : ""}" style="${isNeg ? "background:#fff7f7;" : ""}">
          <td><strong>${esc(r.label)}</strong></td>
          <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
          <td class="num">${r.top3.toFixed(1)}%</td>
          <td class="num">${r.top5.toFixed(1)}%</td>
          <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
          <td class="num">${r.same_ms_wrong_grade}件</td>
          <td class="num"><span class="heat-cell" style="${heatStyle(r.tiers.T3_wild_bg)}">${r.tiers.T3_wild_bg.toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(r.tiers.T4_hard_deg)}">${r.tiers.T4_hard_deg.toFixed(0)}%</span></td>
          <td class="num"><strong>${r.auroc != null ? r.auroc.toFixed(3) : "—"}</strong></td>
        </tr>`;
      })
      .join("");
  }

  const vecVerdict = document.getElementById("mopt-vec-verdict");
  if (vecVerdict && cslsVec && txtVec) {
    const mcRow = opt345.find((r) => r.key === "mean_center_only");
    const baseRr = opt345.find((r) => r.key === "base_ens3_dreg_lab");
    vecVerdict.innerHTML =
      `<strong>ベクトル検索（M-Opt 1〜5）から得られた主要知見：</strong>` +
      `<ul class="short-list">` +
      `<li><strong>① 大型化スケール則と異スケール融合</strong>：単体では <code>SO400M-14</code> が未登録分離 <strong>AUROC 0.787</strong>（Base 0.728 比 +0.059）と最高性能を示す一方、同MS異グレード誤認は増加する（6件→11〜13件）ため、<code>Base</code> の細部感度および <code>DINOv2-reg4 Large</code> 局所パッチと融合する異スケール構成が最良と確認されました。</li>` +
      `<li><strong>② ゼロショット製品名テキスト融合の即時効果（追加推論 0ms）</strong>：事前登録済み製品名・シリーズ・グレード文字列のテキスト埋め込みを 10% 融合することで、ベクトル単独の未登録検知 AUROC が Tab 1 Step 7（0.723）および同一条件 Base（${baseRr ? baseRr.auroc.toFixed(3) : "0.766"}）から <strong>${txtVec.auroc.toFixed(3)}（+0.084）</strong> へ大幅改善しました。一方、抽象的なグレード質感形容詞プロンプトは <code>79.0%</code> へ低下するため不採用としています。</li>` +
      `<li><strong>③ Tab 1 における -11.0pt 低下の原因特定（平均中心化 vs 純粋 CSLS）</strong>：カタログ平均中心化単独では <strong>${mcRow ? mcRow.top1.toFixed(1) : "73.0"}%（-9.0pt）</strong> へ急落したのに対し、平均中心化を除外した<strong>純粋カタログ側 CSLS</strong> は精度崩壊を起こさず、大型4系統＋DINOv2-reg4パッチ併用で <strong>Top-1 ${cslsVec.top1.toFixed(1)}%・Top-5 ${cslsVec.top5.toFixed(1)}%・近似57件 ${cslsVec.hard_group_top1.toFixed(1)}%・異グレード誤認 ${cslsVec.same_ms_wrong_grade}件・T3実環境 ${cslsVec.tiers.T3_wild_bg.toFixed(0)}%</strong> を達成しました（未知スコアのみ CSLS 適用前のテキスト融合類似度から算出する分離設計が最適です）。</li>` +
      `</ul>`;
  }

  // M-Opt 6 VLM comparison table
  const tb6 = document.getElementById("mopt6-tbody");
  if (tb6 && vlmRows.length) {
    tb6.innerHTML = vlmRows
      .map((r) => {
        const isBaseBest = r.key.startsWith("tab1_");
        const pillCls = r.model.includes("Pro") ? "vl" : "ssl";
        const t = r.tiers || {};
        return `
        <tr class="${isBaseBest ? "highlight-row" : ""}">
          <td>
            <span class="family-pill ${pillCls}" style="margin-bottom:2px;display:inline-block;">${esc(r.model)}</span><br>
            <strong>${esc(r.mode)}</strong>
          </td>
          <td class="num"><strong>${r.always_top1.toFixed(1)}%</strong></td>
          <td class="num"><strong>${r.cond_top1.toFixed(1)}%</strong><div style="font-size:0.67rem;color:var(--ink-muted)">対象率 ${r.call_rate_pct.toFixed(0)}%</div></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose || 0)}">${(t.T1_pose || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup || 0)}">${(t.T2_closeup || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg || 0)}">${(t.T3_wild_bg || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg || 0)}">${(t.T4_hard_deg || 0).toFixed(0)}%</span></td>
          <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
          <td class="num">${r.same_ms_wrong_grade}件</td>
          <td class="num"><strong>${r.auroc.toFixed(3)}</strong></td>
          <td class="num">${r.unk_rejected} / 20</td>
          <td class="num"><strong>¥${Math.round(r.cost_1k_cond_std).toLocaleString()}</strong><div style="font-size:0.67rem;color:var(--ink-muted)">最適化: ¥${Math.round(r.cost_1k_cond_opt).toLocaleString()}</div></td>
        </tr>`;
      })
      .join("");
  }

  const vlmVerdict = document.getElementById("mopt-vlm-verdict");
  if (vlmVerdict) {
    const fl = vlmRows.find((r) => r.key === "flash_mv2_top5");
    const pr = vlmRows.find((r) => r.key === "pro_mv2_top5");
    if (fl && pr) {
      vlmVerdict.className = "callout warn";
      vlmVerdict.innerHTML =
        `<strong>M-Opt 6（2視点並置シート）の実測から判明した重要な設計上の制約と分離知見：</strong>` +
        `<ul class="short-list">` +
        `<li><strong>負の検証結果（単一シートへの10小画像圧縮による解像度低下）</strong>：同一3タイル（1540×600px）枠内に5候補×2視点（計10枚）を縦分割配置すると、1候補あたりの画素面積が約4割縮小し、RG/HG/MG 間のモールド・デカール細部が視認困難になります。この結果、近接 T2 では Pro <strong>100.0%</strong> を維持したものの、全体 Top-1 は <strong>Flash 常時 ${fl.always_top1.toFixed(1)}%（条件付 ${fl.cond_top1.toFixed(1)}%）／Pro 常時 ${pr.always_top1.toFixed(1)}%（条件付 ${pr.cond_top1.toFixed(1)}%）</strong> へ低下し、異グレード誤認が 6〜7件 → <strong>10〜13件</strong> へ増加しました。</li>` +
        `<li><strong>正の検証結果（Pro における近似異グレード未登録検知の過去最高到達）</strong>：背面・斜め視点の併記によりバックパックやプロポーション差異が明瞭となったことで、Gemini Pro の未登録検知性能は <strong>全体 AUROC ${pr.auroc.toFixed(3)}（19/20 棄却）・特に高難度「同MS異グレード未知」で AUROC ${(pr.hard_unk_auroc || 0).toFixed(3)}</strong> の過去最高値を記録しました。</li>` +
        `<li><strong>推奨実装指針</strong>：型番識別の標準2段階 VLM シートは、1候補あたりの高解像度を維持できる<strong>「1視点高精細シート（適応型赤輪郭線・91.0%）」</strong>を基本構成とし（1次候補生成のみ本節の大型4系統＋テキスト融合＋純粋CSLSへ強化）、多視点確認が必要な場合も単一合成シートに縮小詰め込みせず、<strong>候補ごとの個別高解像度画像添付</strong>として入力する設計が適切です。</li>` +
        `</ul>`;
    }
  }
}

// --------------------------------------------------------------------------
// 8j. Tab 2 Section 05-B: Parts-ID Advanced Optimization (P-Opt 1..6)
// --------------------------------------------------------------------------
function renderPartsAdvancedOpt(pb) {
  const adv = pb && pb.advanced_opt;
  if (!adv) return;

  const opt1 = adv.opt1_postproc || [];
  const opt2 = adv.opt2_rotation || [];
  const opt3 = adv.opt3_clahe || [];
  const opt4 = adv.opt4_scaling || [];
  const opt5 = adv.opt5_manual_rescue || [];
  const opt6 = adv.opt6_vlm_rows || [];

  const dreg = opt4.find((r) => r.key === "p5_with_dreg_patch");
  const clP5 = opt3.find((r) => r.key === "p5_dreg_plus_clahe");
  const fl5 = opt6.find((r) => r.key === "flash_aligned5");
  const pr5 = opt6.find((r) => r.key === "pro_aligned5");
  const fl8 = opt6.find((r) => r.key === "flash_aligned8");

  if (dreg) {
    const el = document.getElementById("popt-kpi-dreg");
    if (el) el.innerHTML = `${dreg.top1.toFixed(1)}% ${fmtDelta(dreg.top1 - 80.0, 1)}`;
    const sub = document.getElementById("popt-kpi-dreg-sub");
    if (sub) sub.textContent = `Top-5 ${dreg.top5.toFixed(1)}%（+2.5pt）／製品内 ${dreg.within_kit_top1.toFixed(1)}%（+2.4pt）／濃灰枠 ${dreg.categories.frame_gray.toFixed(0)}%`;
  }
  if (clP5) {
    const el = document.getElementById("popt-kpi-clahe");
    if (el) el.innerHTML = `${clP5.top5.toFixed(1)}% ${fmtDelta(clP5.top5 - 95.0, 1)}`;
    const sub = document.getElementById("popt-kpi-clahe-sub");
    if (sub) sub.textContent = `80部品中 79部品を Top-5 捕捉（SigLIP 2 単体濃灰枠 35%→50%）`;
  }
  if (pr5 && fl5) {
    const el = document.getElementById("popt-kpi-vlm5");
    if (el) el.innerHTML = `${pr5.cond_top1.toFixed(1)}% ${fmtDelta(pr5.cond_top1 - 88.8, 1)}`;
    const sub = document.getElementById("popt-kpi-vlm5-sub");
    if (sub) sub.textContent = `Flash 条件付 ${fl5.cond_top1.toFixed(1)}%（+5.0pt・¥${Math.round(fl5.cost_1k_cond_std)}/1k・AUC ${fl5.auroc.toFixed(3)}）／未登録20/20棄却`;
  }
  if (fl8) {
    const el = document.getElementById("popt-kpi-vlm8");
    if (el) el.textContent = `${fl8.always_top1.toFixed(1)}% / ${fl8.auroc.toFixed(3)}`;
    const sub = document.getElementById("popt-kpi-vlm8-sub");
    if (sub) sub.textContent = `閉集合常時 ${fl8.always_top1.toFixed(1)}%（P-T3 ${fl8.tiers["P-T3"].toFixed(1)}%）vs 未知棄却 ${fl8.unk_rejected}/20（Top-5 優位）`;
  }

  // P-Opt 1
  const tb1 = document.getElementById("popt1-tbody");
  if (tb1) {
    tb1.innerHTML = opt1
      .map((r) => `
      <tr class="${r.key === "pure_csls_no_center" || r.key === "sift_ransac_rerank" || r.key === "geo_shape_rerank" ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num"><strong>${r.top5.toFixed(1)}%</strong></td>
        <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
        <td class="num">${r.categories.frame_gray.toFixed(0)}%</td>
        <td class="num">${r.auroc != null ? r.auroc.toFixed(3) : "—"}</td>
      </tr>`)
      .join("");
  }

  // P-Opt 4
  const tb4 = document.getElementById("popt4-tbody");
  if (tb4) {
    tb4.innerHTML = opt4
      .map((r) => {
        const isNeg = r.key === "siglip2_large_rot4";
        const isWin = r.key === "p5_with_dreg_patch" || r.key === "p_ultra_vec";
        return `
        <tr class="${isWin ? "highlight-row" : ""}" style="${isNeg ? "background:#fff7f7;" : ""}">
          <td><strong>${esc(r.label)}</strong></td>
          <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
          <td class="num">${r.top3.toFixed(1)}%</td>
          <td class="num"><strong>${r.top5.toFixed(1)}%</strong></td>
          <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
          <td class="num">${r.categories.frame_gray.toFixed(0)}%</td>
          <td class="num"><strong>${r.auroc != null ? r.auroc.toFixed(3) : "—"}</strong></td>
        </tr>`;
      })
      .join("");
  }

  // P-Opt 2
  const tb2 = document.getElementById("popt2-tbody");
  if (tb2) {
    tb2.innerHTML = opt2
      .map((r) => `
      <tr class="${r.key === "p5_rot4" || r.key === "s2_rot4_plus_pca" ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
        <td class="num">${r.categories.armor_white.toFixed(0)}%</td>
        <td class="num">${r.categories.frame_gray.toFixed(0)}%</td>
      </tr>`)
      .join("");
  }

  // P-Opt 3
  const tb3 = document.getElementById("popt3-tbody");
  if (tb3) {
    tb3.innerHTML = opt3
      .map((r) => `
      <tr class="${r.key === "p5_dreg_plus_clahe" || r.key === "s2_natural_plus_clahe" ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num"><strong>${r.top5.toFixed(1)}%</strong></td>
        <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
        <td class="num">${r.categories.armor_white.toFixed(0)}%</td>
        <td class="num"><strong>${r.categories.frame_gray.toFixed(0)}%</strong></td>
      </tr>`)
      .join("");
  }

  const pVecVerdict = document.getElementById("popt-vec-verdict");
  if (pVecVerdict) {
    pVecVerdict.innerHTML =
      `<strong>微細部品ベクトル最適化（P-Opt 1〜4）の要点：</strong>` +
      `① パッチ抽出部を <code>DINOv2-reg4 Large</code> へ換装すると全指標が単調向上（<strong>81.2% / Top-5 97.5% / 製品内 86.2%</strong>）。` +
      `② <code>SigLIP 2 Large</code> 単体は意味抽象化過多で <code>61.3%</code> へ低下（負の知見）する一方、18% 融合によりベクトル未知検知 AUROC が <strong>0.871</strong> へ向上。` +
      `③ 8方向(45°)は斜め余白の衝突で横断低下するため <strong>4方向(90°)</strong> が最適。PCA 主軸正規化は白装甲（+15pt）・CLAHE は濃灰フレーム（+15pt・<strong>Top-5 98.8%</strong>）へ選択的に寄与します。`;
  }

  // P-Opt 5
  const tb5 = document.getElementById("popt5-tbody");
  if (tb5) {
    tb5.innerHTML = opt5
      .map((r) => `
      <tr class="${r.key === "manual_domain_csls" ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.categories.armor_white.toFixed(0)}%</td>
        <td class="num">${r.categories.frame_gray.toFixed(0)}%</td>
      </tr>`)
      .join("");
  }

  // P-Opt 6
  const tb6 = document.getElementById("popt6-tbody");
  if (tb6 && opt6.length) {
    tb6.innerHTML = opt6
      .map((r) => {
        const isRec = r.key === "flash_aligned5" || r.key === "pro_aligned5";
        const pillCls = r.model.includes("Pro") ? "vl" : "ssl";
        const t = r.tiers || {};
        const c = r.categories || {};
        return `
        <tr class="${isRec ? "highlight-row" : ""}">
          <td>
            <span class="family-pill ${pillCls}" style="margin-bottom:2px;display:inline-block;">${esc(r.model)}</span><br>
            <strong>${esc(r.mode)}</strong>
          </td>
          <td class="num"><strong>${r.always_top1.toFixed(1)}%</strong></td>
          <td class="num"><strong>${r.cond_top1.toFixed(1)}%</strong><div style="font-size:0.67rem;color:var(--ink-muted)">対象率 ${r.call_rate_pct.toFixed(1)}%</div></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T1"] || 0)}">${(t["P-T1"] || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T2"] || 0)}">${(t["P-T2"] || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T3"] || 0)}">${(t["P-T3"] || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(c.armor_white || 0)}">${(c.armor_white || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(c.frame_gray || 0)}">${(c.frame_gray || 0).toFixed(0)}%</span></td>
          <td class="num"><strong>${r.auroc.toFixed(3)}</strong></td>
          <td class="num">${r.unk_rejected} / 20</td>
          <td class="num"><strong>¥${Math.round(r.cost_1k_cond_std).toLocaleString()}</strong><div style="font-size:0.67rem;color:var(--ink-muted)">最適化: ¥${Math.round(r.cost_1k_cond_opt).toLocaleString()}</div></td>
        </tr>`;
      })
      .join("");
  }

  const pVlmVerdict = document.getElementById("popt-vlm-verdict");
  if (pVlmVerdict && fl5 && pr5 && fl8) {
    pVlmVerdict.innerHTML =
      `<strong>P-Opt 6（自動回転整列＋2出力分離 VLM）の実測結論：</strong>` +
      `<ul class="short-list">` +
      `<li><strong>追加 API 費用 ¥0 での大幅精度向上（Top-5 自動回転整列）</strong>：1次検索の最大一致回転角へ各候補を事前整列し、強制選択と未登録判定を構造分離することで、従来無整列比で <strong>Gemini Flash 常時 85.0% → ${fl5.always_top1.toFixed(1)}%（+3.8pt）・条件付41.2%で ${fl5.cond_top1.toFixed(1)}%（+5.0pt・約¥${Math.round(fl5.cost_1k_cond_std)}/1,000件・P-T3作業台 ${fl5.tiers["P-T3"].toFixed(1)}%）</strong>、<strong>Gemini Pro 条件付 ${pr5.cond_top1.toFixed(1)}%（濃灰枠 ${pr5.categories.frame_gray.toFixed(0)}%）</strong> に到達しつつ、未登録部品を <strong>20/20（100%）棄却（AUROC ${fl5.auroc.toFixed(3)}）</strong> しました。</li>` +
      `<li><strong>Top-5 vs Top-8 候補拡張の明確な運用境界</strong>：Top-8（捕捉率 98.8%）は既知部品の常時精度を <strong>${fl8.always_top1.toFixed(1)}%（P-T3 ${fl8.tiers["P-T3"].toFixed(1)}%・有彩色/武装 100%）</strong> へ引き上げる一方、同時提示候補数の増加により未登録部品での誤誘引が増え、<strong>未知 AUROC が ${fl5.auroc.toFixed(3)} → ${fl8.auroc.toFixed(3)}（棄却 ${fl8.unk_rejected}/20）</strong> へ低下しました。したがって、<strong>未登録部品混入を想定する標準運用は「自動回転整列 Top-5 ＋ 条件付き照合」</strong>、<strong>Tab 1 で型番確定済みの閉集合部品特定は「自動回転整列 Top-8」</strong>と使い分ける設計が合理的です。</li>` +
      `</ul>`;
  }
}

// --------------------------------------------------------------------------
// 9. SECTION 04-C: CLAUDE MULTIMODAL LLM RE-RANKING BENCHMARK (13 CONFIGS)
// --------------------------------------------------------------------------
function renderClaudeRerank() {
  const cr = DATA && DATA.claude_rerank;
  if (!cr || !cr.rows || !cr.rows.length) return;

  const rows = cr.rows;
  const bestSingle = rows.reduce((a, b) => (b.top1 > a.top1 ? b : a), rows[0]);
  const bestHybrid = rows.reduce((a, b) => (b.suit_switch > a.suit_switch ? b : a), rows[0]);
  const confPct = (cr.opus_sonnet_high_conf_ok / Math.max(1, cr.opus_sonnet_high_conf_total)) * 100;
  const opusPct = (cr.opus_same_group_breaks.same_group / cr.opus_same_group_breaks.total) * 100;
  const sonnetPct = (cr.sonnet_same_group_breaks.same_group / cr.sonnet_same_group_breaks.total) * 100;

  const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  setText("claude-kpi-best", `${bestSingle.top1.toFixed(1)}%`);
  setText("claude-kpi-best-sub", `${bestSingle.model_label} / ${bestSingle.effort}（Step 7 ${cr.published_step7_top1}% 比 -${(cr.published_step7_top1 - bestSingle.top1).toFixed(0)}pt, McNemar p=${bestSingle.mcnemar_p.toFixed(3)}）`);
  setText("claude-kpi-hybrid", `${bestHybrid.suit_switch.toFixed(1)}%`);
  setText("claude-kpi-hybrid-sub", `${bestHybrid.model_label} high / xhigh（+3.0pt・Oracle上限 ${bestHybrid.oracle}%・要追試）`);
  setText("claude-kpi-conf", `${confPct.toFixed(1)}%`);
  setText("claude-kpi-conf-sub", `Opus+Sonnet 10構成合計 ${cr.opus_sonnet_high_conf_ok} / ${cr.opus_sonnet_high_conf_total} 件正解`);
  setText("claude-kpi-samegrp", `${opusPct.toFixed(0)}–${sonnetPct.toFixed(0)}%`);
  setText("claude-kpi-samegrp-sub", `Opus ${cr.opus_same_group_breaks.same_group}/${cr.opus_same_group_breaks.total}・Sonnet ${cr.sonnet_same_group_breaks.same_group}/${cr.sonnet_same_group_breaks.total} が同MS異グレード誤認`);

  const tbody = document.getElementById("claude-rerank-tbody");
  if (tbody) {
    const pt = cr.published_step7_tiers || {};
    const baselineRow = `
      <tr class="highlight-row">
        <td>
          <span class="family-pill ssl" style="margin-bottom:2px;display:inline-block;">基準・埋め込み</span><br>
          <strong>公開 Step 7（候補元・Top-3 94% / 候補再現率 ${cr.candidate_recall}%）</strong>
        </td>
        <td class="num"><strong>${cr.published_step7_top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T1_pose || 92)}">${(pt.T1_pose || 92).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T2_closeup || 96)}">${(pt.T2_closeup || 96).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T3_wild_bg || 84)}">${(pt.T3_wild_bg || 84).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T4_hard_deg || 72)}">${(pt.T4_hard_deg || 72).toFixed(0)}%</span></td>
        <td class="num"><strong>82.5%</strong></td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">7.15 s</td>
        <td class="num">—</td>
        <td class="num"><strong>$0.00</strong><div style="font-size:0.67rem;color:var(--ink-muted)">API費 ¥0</div></td>
      </tr>`;

    const modelPill = { opus: "vl", sonnet: "ssl", haiku: "cnn" };
    const cfgRows = rows
      .map((r) => {
        const isBest = r.key === "opus-max" || r.key === "sonnet-high" || r.key === "sonnet-xhigh";
        const t = r.tiers || {};
        const pStr = r.mcnemar_p < 0.001 ? "<0.001" : r.mcnemar_p.toFixed(3);
        const capWarn = r.max_output_single_call >= 120000 ? '<div style="font-size:0.65rem;color:var(--vermilion)">128K上限到達</div>' : "";
        return `
        <tr class="${isBest ? "highlight-row" : ""}">
          <td>
            <span class="family-pill ${modelPill[r.model] || ""}" style="margin-bottom:2px;display:inline-block;">${esc(r.model_label)}</span>
            <strong style="margin-left:4px;font-family:var(--font-mono);">${esc(r.effort)}</strong>
            ${capWarn}
          </td>
          <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose || 0)}">${(t.T1_pose || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup || 0)}">${(t.T2_closeup || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg || 0)}">${(t.T3_wild_bg || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg || 0)}">${(t.T4_hard_deg || 0).toFixed(0)}%</span></td>
          <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
          <td class="num">+${r.fixes} / -${r.breaks}<div style="font-size:0.66rem;color:var(--ink-muted)">p=${pStr}</div></td>
          <td class="num">${r.hybrid_high_conf}%<div style="font-size:0.66rem;color:var(--ink-muted)">hi ${r.high_conf_ok}/${r.high_conf_total}</div></td>
          <td class="num"><strong>${r.suit_switch}%</strong><div style="font-size:0.66rem;color:var(--ink-muted)">Oracle ${r.oracle}%</div></td>
          <td class="num">${r.wall_s_per_q.toFixed(2)} s</td>
          <td class="num">${r.thinking_tokens.toLocaleString()}</td>
          <td class="num"><strong>$${r.cost_usd_1k.toFixed(2)}</strong><div style="font-size:0.66rem;color:var(--ink-muted)">約¥${r.cost_jpy_1k.toLocaleString()}</div></td>
        </tr>`;
      })
      .join("");

    tbody.innerHTML = baselineRow + cfgRows;
  }

  // Effort vs Top-1 SVG Chart (Opus / Sonnet / Haiku + Step 7 reference)
  const svgWrap = document.getElementById("claude-effort-svg-wrap");
  if (svgWrap) {
    const W = 760, H = 220, padL = 52, padR = 135, padT = 22, padB = 34;
    const efforts = ["low", "medium", "high", "xhigh", "max"];
    const xOf = (idx) => padL + (idx / (efforts.length - 1)) * (W - padL - padR);
    const yMin = 35, yMax = 95;
    const yOf = (val) => padT + ((yMax - val) / (yMax - yMin)) * (H - padT - padB);

    const series = [
      { id: "opus", label: "Opus 単体", color: "#1d4ed8", dash: "", pts: rows.filter((r) => r.model === "opus") },
      { id: "sonnet", label: "Sonnet 単体", color: "#059669", dash: "", pts: rows.filter((r) => r.model === "sonnet") },
      { id: "sonnet-hyb", label: "Sonnet 別機体のみ", color: "#059669", dash: "5,4", field: "suit_switch", pts: rows.filter((r) => r.model === "sonnet") },
      { id: "haiku", label: "Haiku 単体", color: "#d97706", dash: "", pts: rows.filter((r) => r.model === "haiku") },
    ];

    const yTicks = [40, 50, 60, 70, 80, 86, 90];
    const gridSvg = yTicks
      .map((yv) => {
        const y = yOf(yv);
        const isBase = yv === 86;
        return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${isBase ? "#c81e1e" : "#e5e3dc"}" stroke-width="${isBase ? 1.4 : 1}" ${isBase ? 'stroke-dasharray="6,4"' : ""}/>
                <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="${isBase ? "#c81e1e" : "#5b6673"}" font-family="IBM Plex Mono, monospace">${yv}%</text>`;
      })
      .join("");

    const xSvg = efforts
      .map((ef, i) => `<text x="${xOf(i)}" y="${H - 12}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151" font-family="IBM Plex Mono, monospace">${ef}</text>`)
      .join("");

    const linesSvg = series
      .map((s) => {
        const coords = s.pts.map((r) => {
          const xi = efforts.indexOf(r.effort);
          const val = s.field ? r[s.field] : r.top1;
          return { x: xOf(xi), y: yOf(val), val };
        });
        const d = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
        const dots = coords
          .map((c) => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.6" fill="${s.color}" stroke="#fff" stroke-width="1.2"/>`)
          .join("");
        return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>${dots}`;
      })
      .join("");

    const legendItems = [
      { label: "公開 Step 7 (86%)", color: "#c81e1e", dash: "6,4" },
      ...series.map((s) => ({ label: s.label, color: s.color, dash: s.dash })),
    ];
    const legendSvg = legendItems
      .map((item, idx) => {
        const y = padT + 10 + idx * 20;
        const x = W - padR + 12;
        return `<line x1="${x}" y1="${y}" x2="${x + 18}" y2="${y}" stroke="${item.color}" stroke-width="2.2" ${item.dash ? `stroke-dasharray="${item.dash}"` : ""}/>
                <text x="${x + 24}" y="${y + 3.5}" font-size="10.5" fill="#374151">${esc(item.label)}</text>`;
      })
      .join("");

    svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:780px;height:auto;display:block;margin:0 auto;background:var(--bg);border:1px solid var(--border);border-radius:6px;">
      ${gridSvg}${xSvg}${linesSvg}${legendSvg}
    </svg>`;
  }

  // Complementarity + Ensemble + Catalog Defects
  const compWrap = document.getElementById("claude-complement-wrap");
  if (compWrap) {
    const ens = cr.ensembles || {};
    const fixesHtml = (cr.fix_highlights || [])
      .map((f) => `<li><strong>${esc(f.label)}</strong>（${esc(f.tier)}）— Opus/Sonnet <strong>${f.fixed_of_10} / 10</strong> 構成が修正</li>`)
      .join("");
    const defectsHtml = (cr.catalog_defects || [])
      .map((d) => `<li>${esc(d)}</li>`)
      .join("");
    compWrap.innerHTML = `
      <div style="margin-bottom:10px;">
        <strong>① Claude が再現性高く救済した「公開 Step 7 の別機体誤認」</strong>
        <ul class="short-list" style="margin-top:4px;">${fixesHtml}</ul>
      </div>
      <div style="margin-bottom:10px;">
        <strong>② 多数決アンサンブル（単体でも Step 7 に届かず）</strong>
        <p style="margin:4px 0 0;color:var(--ink-secondary);">
          Opus 5構成多数決 <strong>${ens.opus?.majority_vote_top1 ?? 77}%</strong> ／ Sonnet 5構成多数決 <strong>${ens.sonnet?.majority_vote_top1 ?? 81}%</strong> ／ Opus+Sonnet 10構成多数決 <strong>${ens["opus+sonnet"]?.majority_vote_top1 ?? 82}%</strong>。写真1枚ではスケール手がかりが乏しいため、グレード判別は埋め込み（DINOv2パッチMaxSim）が優位です。
        </p>
      </div>
      <div>
        <strong>③ 副次的に発見されたデータ品質・再現性課題（今後の埋め込み改善余地）</strong>
        <ul class="short-list" style="margin-top:4px;">${defectsHtml}</ul>
      </div>`;
  }

  const verdictEl = document.getElementById("claude-rerank-verdict");
  if (verdictEl) {
    verdictEl.innerHTML =
      `<strong>Claude 13構成リランク検証の設計結論（Gemini 2段階照合との比較整理）：</strong>` +
      `<ul class="short-list">` +
      `<li><strong>単体では Step 7（86.0%）を超えず・推論レベル増強の費用対効果は低い</strong>：最高は Opus / max の <strong>83.0%</strong>（1問28秒・$65.05/1,000問）、Sonnet / max では 128K トークン上限到達により <strong>76.0%</strong> へ低下、Haiku は 42〜50% で不向きでした。</li>` +
      `<li><strong>Gemini 91.0%（Section 04）との差の要因</strong>：Section 04 の Gemini 検証は「元解像度＋雑多背景時の適応型赤輪郭線＋1視点高解像度シート＋低マージン45%条件付き発動」であるのに対し、本 Claude 検証は「T3/T4 340px サムネイル制約＋各候補3視点縮小シート＋全100件置換」というより厳しい条件差があります（M-Opt 6 でも多視点縮小シートで Gemini Top-1 が 83–84% へ低下した現象と整合）。</li>` +
      `<li><strong>運用推奨</strong>：標準本番は <strong>Step 7 ＋ Gemini Flash 適応型赤輪郭線（91.0%・約¥80/1,000件）</strong> を第一推奨とし、Claude を併用する場合は <strong>Sonnet low〜high（1.2〜2.0秒・$5.27〜6.22/1,000問）</strong> で「別機体への変更のみ採用し、同一機体内のグレード判別は埋め込みに委ねる」構成を新規評価データで追試の上で適用する方針が合理的です。</li>` +
      `</ul>`;
  }
}

// --------------------------------------------------------------------------
// Init
// --------------------------------------------------------------------------
async function init() {
  setupScrollUI();
  setupReportTabs();
  setupModal();
  setupPartModal();
  setupTableSort();
  setupDownloadButtons();

  try {
    if (window.__PRELOADED_DATA__) {
      DATA = window.__PRELOADED_DATA__;
    } else {
      const res = await fetch("data/benchmark_data.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      DATA = await res.json();
    }
    renderSummaryKPIs();
    renderBackbones();
    renderAblation();
    renderVlmBenchmark();
    renderContourBgStudy();
    renderModelAdvancedOpt();
    renderClaudeRerank();
    renderErrorSection();
    renderOpenSet();
    renderExplorer();
    renderPartsReport();
  } catch (err) {
    console.error("Failed to load benchmark_data.json:", err);
    document.getElementById("kpi-strip").innerHTML =
      `<div class="callout warn" style="grid-column:1/-1;">ベンチマークデータの読み込みに失敗しました: ${esc(err.message)}</div>`;
  }
}

init();
