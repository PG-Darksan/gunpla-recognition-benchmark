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
// 1. Scroll progress & active nav highlight
// --------------------------------------------------------------------------
function setupScrollUI() {
  const bar = document.getElementById("scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a"));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function onScroll() {
    const h = document.documentElement;
    const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
    bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;

    const y = window.scrollY + 120;
    let activeId = sections[0]?.id;
    for (const sec of sections) {
      if (sec.offsetTop <= y) activeId = sec.id;
    }
    navLinks.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${activeId}`);
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

// --------------------------------------------------------------------------
// 2. Hero KPIs & Executive Summary Hydration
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
    ? `ベクトル単独 ${best.top1}% → 適応型・輪郭強調＋背景あり Gemini 2段階で Flash/Pro とも 91.0% 到達`
    : (proHyb
      ? `ベクトル単独 ${best.top1}% → 僅差45%のみGemini発動で T1/T2 100%・T3 84%・T4 72%`
      : `MRR: ${best.mrr.toFixed(3)} ／ 実環境T3: ${best.tiers.T3_wild_bg.top1}% ／ 高難度T4: ${best.tiers.T4_hard_deg.top1}%`);

  document.getElementById("kpi-best-t3").textContent = `${best.top3.toFixed(1)}%`;
  document.getElementById("kpi-best-t3-sub").textContent =
    `Top-5 到達率: ${best.top5.toFixed(1)}%（候補3件UIで実用レベル到達）`;

  document.getElementById("kpi-auc").textContent = aucBest.toFixed(3);
  document.getElementById("kpi-auc-sub").textContent = DATA.open_set.gemini_pro_pc
    ? `ベクトル単体 ${aucVec.toFixed(3)} → 適応型Pro ${aucBest.toFixed(3)}（Flash減光BG輪郭は 0.987・20/20棄却）`
    : `独立未知キット AUROC ${DATA.open_set.breakdown?.easy_unk_auroc?.toFixed(3) || "--"}`;

  // Hydrate Executive Summary bullets with 100% real measured metrics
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
      `生画像・1枚登録の同一条件で <strong>SigLIP 2 Base-384（${s2.top1}%）</strong>・<strong>SigLIP Base-384（${s1.top1}%・T1ポーズ100%）</strong> が CLIP-B/32（${cb.top1}%）や DINOv2-B グローバル（${db.top1}%）を圧倒。2モデルの融合だけでカタログ1枚のまま <strong>${a4 ? a4.top1 : 81}%</strong> に到達します。`;
  }
  if (a2 && nf) {
    document.getElementById("tk-2").innerHTML =
      `ピクセル消去（rembg）は白装甲を侵食し SigLIP 2 が <strong>${nf.pixel_rembg_siglip2.before}% → ${nf.pixel_rembg_siglip2.after}%（${nf.pixel_rembg_siglip2.delta}pt）</strong> へ暴落。また「輪郭強調＋背景保持」も埋め込み検索では解像度損失と赤線OODで <strong>52〜67%</strong> に留まり、<strong>1次検索は「被写体BBoxクロップ＋Letterbox」</strong>が全5モデルで圧勝します（一方 <strong>2次VLMでは赤輪郭線＋背景が劇的に有効</strong>）。`;
  }
  if (a6 && dp) {
    document.getElementById("tk-3").innerHTML =
      `DINOv2-B はグローバル表現ではポーズ差に弱く <strong>${dp.global_nobg}%</strong> に留まる一方、前景16×16パッチの<strong>局所MaxSim</strong>なら <strong>${dp.patch_maxsim_nobg}%（+${(dp.patch_maxsim_nobg - dp.global_nobg).toFixed(1)}pt）</strong> へ急回復。Top-12 候補に対する<strong>前景Lab色度＋DINOv2パッチ再順位</strong>で、カタログ1枚のまま <strong>Top-1 ${a6.top1}%（Top-3 ${a6.top3}%）</strong> まで伸ばせます。`;
  }
  if (a6 && best && nf) {
    document.getElementById("tk-4").innerHTML =
      `正面1枚では背面アクションポーズに物理的限界があります。正面・背面・斜めの3アングル登録＋3視点パッチ再順位で <strong>Top-1 ${best.top1}%（Top-3 ${best.top3}% / 実環境T3 ${best.tiers.T3_wild_bg.top1}%）</strong> へ到達。なおカタログ平均中心化＋CSLSは近似クラスタを誤減点し <strong>${nf.csls_centering_3v.before}% → ${nf.csls_centering_3v.after}%（${nf.csls_centering_3v.delta}pt）</strong> と逆効果でした。`;
  }
  if (vlm && proHyb && flHyb) {
    document.getElementById("tk-5").innerHTML = flAdap && prAdap
      ? `Gemini 100枚丸投げ（80〜82%）より「Step 7 Top-5 ＋ 僅差45%のみ2段階照合」が全項目で圧勝。さらに雑多背景時のみ自動で赤輪郭線を付与する<strong>適応型・輪郭強調＋背景あり</strong>により、<strong>Flash 単体でも全件 ${flAdap.always_top1}%（条件45% ${flAdap.hybrid_top1}%・約¥${Math.round(flHyb.cost_1k_jpy_std)}/1k件・T3実環境 76%→92%！）</strong>、Pro と並ぶ最高精度へ到達します。`
      : `Gemini に100枚カタログを丸投げすると <strong>Flash 82% / Pro 80%</strong>（約9,800 tok・¥610〜¥3,488/1,000件）に留まる一方、Step 7 の僅差45%のみ Top-5 を照合させると <strong>Top-1 ${proHyb.top1}%（Flash ${flHyb.top1}%・約¥${Math.round(flHyb.cost_1k_jpy_std)}/1,000件）</strong> かつ <strong>未知検知 AUROC ${aucBest.toFixed(3)}（19/20棄却）</strong> を達成します。`;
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
            初期CLIPでは <strong>${k.a0_rank}位</strong>（誤認先：${esc(wrong.name)}）だった難問が、被写体クロップ＋SigLIP 2/1融合＋3視点パッチ＆色彩リランクにより <strong>1位正解</strong>へ改善。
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
                ? `MS自体は正しく捕捉したが、同機体クラスタ（${esc(k.group)}）内の別グレード・派生版と僅差で入れ替わり。${k.af_hit3 ? "Top-3候補UIまたはVLM 2段階確認で救済可能。" : ""}`
                : `強い角度変化・部分遮蔽・背景干渉によりシルエット特徴が接近。${k.af_hit3 ? "Top-3候補内には正解を捕捉済み。" : "多視点カタログ追加やVLM比較が有効。"}`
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
    { key: "gemini_flash_pc_hybrid", label: "Flash 条件45% (¥80)", xVal: null, col: "#0f766e", dy: -9, dx: -8, anc: "end" },
    { key: "gemini_flash_pc_all", label: "Flash 全件 (¥179)", xVal: null, col: "#0f766e", dy: 17, dx: 0, anc: "middle" },
    { key: "gemini_flash_direct100", label: "Flash 単独100枚 (¥610)", xVal: null, col: "#b45309", dy: 4, dx: -9, anc: "end" },
    { key: "gemini_pro_pc_hybrid", label: "Pro 条件45% (¥696)", xVal: null, col: "#1d4ed8", dy: -12, dx: 0, anc: "middle" },
    { key: "gemini_pro_pc_all", label: "Pro 全件 (¥1,547)", xVal: null, col: "#4f46e5", dy: 18, dx: 38, anc: "end" },
    { key: "gemini_pro_direct100", label: "Pro 単独100枚 (¥3,488)", xVal: null, col: "#c81e1e", dy: 15, dx: -9, anc: "end" },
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
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#5b6673">1,000クエリあたり標準API費用（円・対数スケール、左上ほど高コスパ）</text>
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
      `<strong>ベクトル単体 vs Gemini VLM の決定的な差：</strong> ベクトル単体では独立未知 AUROC <strong>${os.breakdown.easy_unk_auroc.toFixed(3)}</strong>・同MS別グレード未知 AUROC <strong>${os.breakdown.hard_unk_auroc.toFixed(3)}</strong> に留まりますが、<strong>Gemini Pro 2段階</strong>を噛ませると独立未知 <strong>${os.gemini_pro_pc.easy_unk_auroc.toFixed(3)}</strong>・同MS別グレード未知 <strong>${os.gemini_pro_pc.hard_unk_auroc.toFixed(3)}</strong>（Flash でも <strong>${os.gemini_flash_pc.auroc.toFixed(3)}</strong>）へ劇的に分離できます。`;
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

// --------------------------------------------------------------------------
// Init
// --------------------------------------------------------------------------
async function init() {
  setupScrollUI();
  setupModal();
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
    renderErrorSection();
    renderOpenSet();
    renderExplorer();
  } catch (err) {
    console.error("Failed to load benchmark_data.json:", err);
    document.getElementById("kpi-strip").innerHTML =
      `<div class="callout warn" style="grid-column:1/-1;">ベンチマークデータの読み込みに失敗しました: ${esc(err.message)}</div>`;
  }
}

init();
