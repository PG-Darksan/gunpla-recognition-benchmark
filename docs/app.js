/* ==========================================================================
   Gunpla Visual Identification Report — Interactive 2-Level Tabbed App
   2026-12-06 Exact 9-Model Re-Measurement & Official API Pricing Edition
   ========================================================================== */

const TIER_LABELS = {
  T1_pose: "T1 ポーズ",
  T2_closeup: "T2 近接",
  T3_wild_bg: "T3 実環境",
  T4_hard_deg: "T4 高難度",
};

const PART_TIER_LABELS = {
  "P-T1": "P-T1 スタジオ",
  "P-T2": "P-T2 任意回転",
  "P-T3": "P-T3 作業台",
};

const PART_CAT_LABELS = {
  armor_color: "有彩色外装",
  armor_white: "白・単色外装",
  frame_gray: "濃灰フレーム",
  weapon_equip: "武装・装備",
};

const KIT_SHORT_LABELS = {
  h191: "HGUC RX-78-2",
  h234: "HGUC シャアザクII",
  wmh03: "HG エアリアル",
  h171: "HGCE ストライク",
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

const MODEL_COLORS = {
  "gemini-2.5-flash": "#94a3b8",
  "gemini-3.5-flash-lite": "#64748b",
  "gemini-3-flash": "#d97706",
  "gemini-3.8-flash-tiered": "#0284c7",
  "gemini-4-hydrogen-medium": "#0f766e",
  "gemini-4-neon-medium": "#1d4ed8",
  "gemini-4-carbon-medium": "#4f46e5",
  "claude-sonnet-5-5-medium": "#ea580c",
  "claude-opus-5-5-medium": "#b91c1c",
};

const MODEL_SHORT = {
  "gemini-2.5-flash": "2.5 Flash",
  "gemini-3.5-flash-lite": "3.5 Lite",
  "gemini-3-flash": "3 Flash",
  "gemini-3.8-flash-tiered": "3.8 Flash",
  "gemini-4-hydrogen-medium": "4 Hydrogen",
  "gemini-4-neon-medium": "4 Neon",
  "gemini-4-carbon-medium": "4 Carbon",
  "claude-sonnet-5-5-medium": "Sonnet 5.5",
  "claude-opus-5-5-medium": "Opus 5.5",
};

const SUBTAB_DEFAULTS = {
  overview: "ov-summary",
  model: "m-overview",
  parts: "p-overview",
};

let DATA = null;
let currentSort = { key: "top1", asc: false };
let currentCaseTab = "rescued";
let currentPartCaseTab = "rescued";
let activeReportTab = "overview";
const activeSubTabs = { ...SUBTAB_DEFAULTS };
let activeOvScatter = "model";

function $(id) {
  return document.getElementById(id);
}

function setText(id, val) {
  const el = $(id);
  if (el) el.textContent = val;
}

function setHtml(id, val) {
  const el = $(id);
  if (el) el.innerHTML = val;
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

function heatStyle(val) {
  if (val >= 90) return "background:#dcfce7;color:#14532d;";
  if (val >= 76) return "background:#e0f2fe;color:#0c4a6e;";
  if (val >= 56) return "background:#fef9c3;color:#713f12;";
  if (val >= 35) return "background:#ffedd5;color:#7c2d12;";
  return "background:#fee2e2;color:#7f1d1d;";
}

function fmtDelta(d, decimals = 1) {
  const s = d >= 0 ? `+${d.toFixed(decimals)}` : d.toFixed(decimals);
  return `<span class="delta-badge ${d < 0 ? "warn" : ""}">${s}</span>`;
}

function fmtYen(v) {
  return `¥${Math.round(v).toLocaleString()}`;
}

function fmtSec(v) {
  return v != null ? `${Number(v).toFixed(1)}s` : "—";
}

function partKitShort(p) {
  return p.kit_short || KIT_SHORT_LABELS[p.slug] || p.kit_name || "";
}

function vendorPill(vendor) {
  if (vendor === "Google") return `<span class="vendor-pill google">Google</span>`;
  if (vendor === "Anthropic") return `<span class="vendor-pill anthropic">Anthropic</span>`;
  return `<span class="vendor-pill vec">自前埋込</span>`;
}

function modelRoleBadge(key) {
  if (key === "gemini-4-neon-medium") return `<span class="rec-badge top">推奨バランス</span>`;
  if (key === "gemini-4-hydrogen-medium") return `<span class="rec-badge">高コスパ主力</span>`;
  if (key === "gemini-4-carbon-medium") return `<span class="rec-badge top">最高精度枠</span>`;
  if (key === "gemini-3.8-flash-tiered") return `<span class="rec-badge">実用下限</span>`;
  if (key === "gemini-2.5-flash" || key === "gemini-3.5-flash-lite" || key === "gemini-3-flash") {
    return `<span class="rec-badge warn">精度劣化</span>`;
  }
  return "";
}

function modelCellHtml(r, showSwarm = false) {
  const extra = showSwarm && r.swarm_model_id !== r.api_model_id
    ? ` <span class="price-sub" style="display:inline;">(Swarm: <code>${esc(r.swarm_model_id)}</code>)</span>`
    : "";
  return `
    <div>
      ${vendorPill(r.vendor)} <strong>${esc(r.display_name)}</strong>${modelRoleBadge(r.key)}
    </div>
    <div><span class="model-id-code">${esc(r.api_model_id)}</span>${extra}</div>`;
}

// ==========================================================================
// 1. 2-Level Tab Navigation & Scroll Progress
// ==========================================================================
function updateScrollProgress() {
  const bar = $("scroll-progress");
  if (!bar) return;
  const h = document.documentElement;
  const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
  bar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
}

function switchSubTab(group, subId, updateUrl = true) {
  const validSub = $(`subpane-${subId}`) ? subId : SUBTAB_DEFAULTS[group];
  activeSubTabs[group] = validSub;

  document.querySelectorAll(`[data-subpane-group="${group}"]`).forEach((el) => {
    el.classList.toggle("hidden", el.id !== `subpane-${validSub}`);
  });
  document.querySelectorAll(`[data-subtab-group="${group}"]`).forEach((btn) => {
    const active = btn.dataset.subtab === validSub;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  if (updateUrl) syncUrl();
  window.scrollTo({ top: 0, behavior: "instant" });
  updateScrollProgress();
}

function switchReportTab(tab, subId = null, updateUrl = true) {
  activeReportTab = ["overview", "model", "parts"].includes(tab) ? tab : "overview";

  ["overview", "model", "parts"].forEach((t) => {
    const active = t === activeReportTab;
    const pane = $(`pane-${t}`);
    const sbar = $(`subtab-bar-${t}`);
    if (pane) pane.classList.toggle("hidden", !active);
    if (sbar) {
      sbar.classList.toggle("hidden", !active);
      sbar.style.display = active ? "flex" : "none";
    }
  });

  document.querySelectorAll("[data-report-tab]").forEach((btn) => {
    const active = btn.dataset.reportTab === activeReportTab;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });

  const notes = {
    overview: "全9モデル × 220問（型番120＋部品100）＝ 1,980件ブラインド実測",
    model: "完成品100製品＋未登録20製品（埋め込み11手法・8段改善・9モデルVLM）",
    parts: "分解部品表 4製品×20部品＝80部品＋未登録20部品（6段改善・9モデルVLM）",
  };
  setText("mode-context-note", notes[activeReportTab]);

  switchSubTab(activeReportTab, subId || activeSubTabs[activeReportTab], false);
  if (updateUrl) syncUrl();
}

function syncUrl() {
  try {
    const url = new URL(window.location.href);
    url.searchParams.set("tab", activeReportTab);
    url.searchParams.set("sub", activeSubTabs[activeReportTab]);
    window.history.replaceState(null, "", url.pathname + url.search);
  } catch (_) {}
}

function setupNavigation() {
  window.addEventListener("scroll", updateScrollProgress, { passive: true });

  document.querySelectorAll("[data-report-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchReportTab(btn.dataset.reportTab, null, true));
  });

  document.querySelectorAll("[data-subtab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const grp = btn.dataset.subtabGroup;
      const sub = btn.dataset.subtab;
      if (grp !== activeReportTab) switchReportTab(grp, sub, true);
      else switchSubTab(grp, sub, true);
    });
  });

  const brand = $("brand-home");
  if (brand) {
    brand.addEventListener("click", (e) => {
      e.preventDefault();
      switchReportTab("overview", "ov-summary", true);
    });
  }

  try {
    const url = new URL(window.location.href);
    const qTab = url.searchParams.get("tab");
    const qSub = url.searchParams.get("sub");
    const hash = window.location.hash || "";
    if (qTab && ["overview", "model", "parts"].includes(qTab)) {
      switchReportTab(qTab, qSub, false);
    } else if (hash.startsWith("#p-") || hash === "#parts") {
      switchReportTab("parts", null, false);
    } else if (hash === "#model") {
      switchReportTab("model", null, false);
    } else {
      switchReportTab("overview", "ov-summary", false);
    }
  } catch (_) {
    switchReportTab("overview", "ov-summary", false);
  }
}

// ==========================================================================
// 2. TAB 1: CROSS-MODEL OVERVIEW & OFFICIAL API PRICING
// ==========================================================================
function renderOverview() {
  const mm = DATA && DATA.multimodel_vlm;
  if (!mm) return;

  const mRows = mm.model_id_rows || [];
  const pRows = mm.parts_id_rows || [];
  const mMap = Object.fromEntries(mRows.map((r) => [r.key, r]));
  const pMap = Object.fromEntries(pRows.map((r) => [r.key, r]));

  const bestModel = mRows.reduce((a, b) => (b.suit_switch.top1 > a.suit_switch.top1 || (b.suit_switch.top1 === a.suit_switch.top1 && b.cond_margin.top1 > a.cond_margin.top1) ? b : a), mRows[0]);
  const bestParts = pRows.reduce((a, b) => (b.cond_margin.top1 > a.cond_margin.top1 ? b : a), pRows[0]);
  const bestModelAuc = mRows.reduce((a, b) => (b.open_set.auroc > a.open_set.auroc ? b : a), mRows[0]);
  const bestPartsAuc = pRows.reduce((a, b) => (b.open_set.auroc > a.open_set.auroc ? b : a), pRows[0]);

  if (bestModel) {
    setHtml("ov-kpi-model-best", `${bestModel.suit_switch.top1.toFixed(1)}% <span class="delta-badge">+${(bestModel.suit_switch.top1 - 86.0).toFixed(1)} pt</span>`);
    setText("ov-kpi-model-best-sub", `Gemini 4 Carbon（単体87%・条件90%）＆ 4 Neon（別機体90%・条件88%）同率最高`);
  }
  if (bestParts) {
    setHtml("ov-kpi-parts-best", `${bestParts.cond_margin.top1.toFixed(1)}% <span class="delta-badge">+${(bestParts.cond_margin.top1 - 80.0).toFixed(1)} pt</span>`);
    setText("ov-kpi-parts-best-sub", `${bestParts.display_name} (${bestParts.api_model_id}) ／ 候補内正答率 ${bestParts.always.in_cand_acc.toFixed(1)}%（上限90.0%）`);
  }
  if (bestModelAuc && bestPartsAuc) {
    setText("ov-kpi-auc-best", `${bestModelAuc.open_set.auroc.toFixed(3)} / ${bestPartsAuc.open_set.auroc.toFixed(3)}`);
    setText("ov-kpi-auc-best-sub", `型番 ${bestModelAuc.display_name} (${bestModelAuc.open_set.direct_unk_rejected}/20棄却) ／ 部品 ${bestPartsAuc.display_name} (${bestPartsAuc.open_set.direct_unk_rejected}/20棄却)`);
  }

  // 3 Recommendation Cards
  const neonM = mMap["gemini-4-neon-medium"];
  const neonP = pMap["gemini-4-neon-medium"];
  const hydM = mMap["gemini-4-hydrogen-medium"];
  const hydP = pMap["gemini-4-hydrogen-medium"];
  const f38M = mMap["gemini-3.8-flash-tiered"];
  const f38P = pMap["gemini-3.8-flash-tiered"];
  const carbM = mMap["gemini-4-carbon-medium"];
  const carbP = pMap["gemini-4-carbon-medium"];

  const recCards = [];
  if (neonM && neonP) {
    recCards.push(`
      <article class="rec-card featured">
        <div class="rec-card-kicker">Tier 1 · 標準本番バランス推奨</div>
        <h4>Gemini 4 Neon <span class="model-id-code">gemini-4-neon</span></h4>
        <div class="rec-card-metrics">
          <span>型番 別機体 ${neonM.suit_switch.top1.toFixed(1)}% (条件 ${neonM.cond_margin.top1.toFixed(1)}%)</span>
          <span>部品 ${neonP.cond_margin.top1.toFixed(1)}%</span>
          <span>AUC ${neonM.open_set.auroc.toFixed(3)} / ${neonP.open_set.auroc.toFixed(3)}</span>
          <span>条件API ${fmtYen(neonM.api_cost.cond_jpy_1k)} / ${fmtYen(neonP.api_cost.cond_jpy_1k)}</span>
        </div>
        <p>Carbon 比で<strong>約3倍高速</strong>（${fmtSec(neonM.measured_sec_per_query)} / ${fmtSec(neonP.measured_sec_per_query)}）・<strong>35%安価</strong>ながら型番 <strong>90.0%</strong>・部品 AUC <strong>0.968（20/20棄却）</strong>を達成。リアルタイム本番の標準推奨。</p>
      </article>`);
  }
  if (hydM && hydP && f38M && f38P) {
    recCards.push(`
      <article class="rec-card emerald">
        <div class="rec-card-kicker">Tier 2 · 高コスパ・低遅延主力（＋年末限定枠）</div>
        <h4>Gemini 4 Hydrogen <span class="model-id-code">gemini-4-hydrogen</span></h4>
        <div class="rec-card-metrics">
          <span>型番 別機体 ${hydM.suit_switch.top1.toFixed(1)}%</span>
          <span>部品 ${hydP.cond_margin.top1.toFixed(1)}%</span>
          <span>AUC ${hydM.open_set.auroc.toFixed(3)} / ${hydP.open_set.auroc.toFixed(3)}</span>
          <span>条件API ${fmtYen(hydM.api_cost.cond_jpy_1k)} / ${fmtYen(hydP.api_cost.cond_jpy_1k)}</span>
        </div>
        <p>Neon の<strong>半額以下・約2倍高速</strong>（${fmtSec(hydM.measured_sec_per_query)} / ${fmtSec(hydP.measured_sec_per_query)}）。2027/1/1以降は <code>3.8 Flash</code> と同定価（$1.50/$7.50）のため長期運用の最安主力（2026年末迄の半額期は 3.8 Flash が ${fmtYen(f38M.api_cost.cond_jpy_1k)}）。</p>
      </article>`);
  }
  if (carbM && carbP) {
    recCards.push(`
      <article class="rec-card amber">
        <div class="rec-card-kicker">Tier 3 · 全指標最高精度・未知40/40完全棄却</div>
        <h4>Gemini 4 Carbon <span class="model-id-code">gemini-4-carbon</span></h4>
        <div class="rec-card-metrics">
          <span>型番 単体 ${carbM.always.top1.toFixed(1)}% / 条件 ${carbM.cond_margin.top1.toFixed(1)}%</span>
          <span>部品 ${carbP.cond_margin.top1.toFixed(1)}% (候補内 ${carbP.always.in_cand_acc.toFixed(1)}%)</span>
          <span>AUC ${carbM.open_set.auroc.toFixed(3)} / ${carbP.open_set.auroc.toFixed(3)}</span>
          <span>条件API ${fmtYen(carbM.api_cost.cond_jpy_1k)} / ${fmtYen(carbP.api_cost.cond_jpy_1k)}</span>
        </div>
        <p>全9モデル中<strong>唯一単体で Step 7 超え（87.0%）</strong>、型番・部品の未登録 <strong>40/40件（100%）を完全棄却</strong>。待ち時間が長い（${fmtSec(carbM.measured_sec_per_query)}）ため高精度バッチ・最終監査向き。</p>
      </article>`);
  }
  setHtml("ov-rec-grid", recCards.join(""));

  // Unified 9-model matrix table
  const baseRow = `
    <tr style="background:var(--surface-alt);">
      <td>${vendorPill("vec")} <strong>埋め込み最終ベースライン</strong><div class="price-sub">型番 Step 7（候補上限96%）／ 部品 P-Step 5（候補上限90%）</div></td>
      <td class="num"><strong>86.0%</strong></td>
      <td class="num">—</td>
      <td class="num">—</td>
      <td class="num">0.723<div class="price-sub">単独</div></td>
      <td class="num"><strong>80.0%</strong></td>
      <td class="num">—</td>
      <td class="num">0.855<div class="price-sub">単独</div></td>
      <td class="num"><strong>¥0 / ¥0</strong><div class="price-sub">自社CPU推論</div></td>
    </tr>`;

  const matrixRows = mRows.map((mr) => {
    const pr = pMap[mr.key];
    const isHi = mr.key === "gemini-4-neon-medium" || mr.key === "gemini-4-hydrogen-medium" || mr.key === "gemini-4-carbon-medium";
    const isBad = mr.always.top1 < 70;
    const promoSub = mr.api_cost.cond_jpy_1k_2027
      ? `<div class="price-sub" style="color:var(--amber);">2027/1〜: ${fmtYen(mr.api_cost.cond_jpy_1k_2027)} / ${pr ? fmtYen(pr.api_cost.cond_jpy_1k_2027) : "—"}</div>`
      : `<div class="price-sub">全件: ${fmtYen(mr.api_cost.always_jpy_1k)} / ${pr ? fmtYen(pr.api_cost.always_jpy_1k) : "—"}</div>`;
    return `
      <tr class="${isHi ? "highlight-row" : ""}" style="${isBad ? "background:#fff8f8;" : ""}">
        <td>${modelCellHtml(mr)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(mr.always.top1)}">${mr.always.top1.toFixed(1)}%</span></td>
        <td class="num"><strong>${mr.cond_margin.top1.toFixed(1)}%</strong></td>
        <td class="num"><strong>${mr.suit_switch.top1.toFixed(1)}%</strong></td>
        <td class="num"><strong>${mr.open_set.auroc.toFixed(3)}</strong><div class="price-sub">棄却 ${mr.open_set.direct_unk_rejected}/20</div></td>
        <td class="num">${pr ? `<span class="heat-cell" style="${heatStyle(pr.always.top1)}">${pr.always.top1.toFixed(1)}%</span>` : "—"}</td>
        <td class="num">${pr ? `<strong>${pr.cond_margin.top1.toFixed(1)}%</strong>` : "—"}</td>
        <td class="num">${pr ? `<strong>${pr.open_set.auroc.toFixed(3)}</strong><div class="price-sub">棄却 ${pr.open_set.direct_unk_rejected}/20</div>` : "—"}</td>
        <td class="num"><strong>${fmtYen(mr.api_cost.cond_jpy_1k)} / ${pr ? fmtYen(pr.api_cost.cond_jpy_1k) : "—"}</strong>${promoSub}</td>
      </tr>`;
  }).join("");

  setHtml("ov-matrix-tbody", baseRow + matrixRows);

  // Key findings (concise 4 bullets)
  setHtml("ov-key-findings", `
    <li><strong>明確な世代断層（3.8 Flash が実用下限）</strong>：<code>gemini-2.5-flash</code>（型番53%/部品71%）・<code>gemini-3.5-flash-lite</code>（62%/70%）・<code>gemini-3-flash-preview</code>（67%/64%）はいずれも埋め込み単体より悪化。<strong><code>gemini-3.8-flash</code> 以上</strong>で初めて 83%+ へ到達。</li>
    <li><strong>Gemini 4 世代の圧倒的な精度と未知検知</strong>：<code>gemini-4-carbon</code> は型番単体 <strong>87.0%・条件 90.0%・AUC 0.981（20/20棄却）</strong>・部品 <strong>87.5%（20/20棄却）</strong>と全40件の未登録を100%棄却。<code>gemini-4-neon</code> も型番別機体 <strong>90.0%</strong>・部品 AUC <strong>0.968（20/20棄却）</strong>を約3倍高速・35%安価に達成。</li>
    <li><strong>Claude 5.5 との比較と再現性</strong>：<code>claude-sonnet-5-5</code> / <code>claude-opus-5-5</code> は型番単体 <strong>78.0%</strong>（12/3計測と小数点まで一致）・部品 81.2%/77.5% で未知検知は優秀（AUC 0.875〜0.938）だが、同一シート条件では同価格帯の Gemini 4 世代が +5〜9pt 優位。</li>
    <li><strong>2段階条件発動（margin &lt; 0.035）の必然性</strong>：全9モデルで全件置換より「確信度の低い約40%のみVLM転送」または「別機体変更のみ採用」が精度・API費用（60%削減）の両面で優位。</li>
  `);

  // Scatter plot switcher
  document.querySelectorAll("[data-ov-scatter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-ov-scatter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeOvScatter = btn.dataset.ovScatter;
      renderOverviewScatter();
    });
  });
  renderOverviewScatter();

  // Official API Pricing Breakdown Table (Subtab 2)
  const priceRows = mRows.map((mr) => {
    const pr = pMap[mr.key];
    const isHi = mr.key === "gemini-4-neon-medium" || mr.key === "gemini-4-hydrogen-medium";
    const inStr = mr.in_usd_2027
      ? `<strong>$${mr.in_usd.toFixed(2)}</strong><div class="price-sub" style="color:var(--amber);">2027/1〜 $${mr.in_usd_2027.toFixed(2)}</div>`
      : `<strong>$${mr.in_usd.toFixed(2)}</strong>`;
    const outStr = mr.out_usd_2027
      ? `<strong>$${mr.out_usd.toFixed(2)}</strong><div class="price-sub" style="color:var(--amber);">2027/1〜 $${mr.out_usd_2027.toFixed(2)}</div>`
      : `<strong>$${mr.out_usd.toFixed(2)}</strong>`;
    const mCond27 = mr.api_cost.cond_jpy_1k_2027 ? `<div class="price-sub" style="color:var(--amber);">2027/1〜 ${fmtYen(mr.api_cost.cond_jpy_1k_2027)}</div>` : "";
    const pCond27 = pr && pr.api_cost.cond_jpy_1k_2027 ? `<div class="price-sub" style="color:var(--amber);">2027/1〜 ${fmtYen(pr.api_cost.cond_jpy_1k_2027)}</div>` : "";
    return `
      <tr class="${isHi ? "highlight-row" : ""}">
        <td>
          ${modelCellHtml(mr, true)}
          <div class="price-sub">${esc(mr.price_note)}</div>
        </td>
        <td class="num">${inStr}</td>
        <td class="num">${outStr}</td>
        <td class="num">$${mr.cached_usd.toFixed(3)}</td>
        <td class="num"><strong>${fmtYen(mr.api_cost.always_jpy_1k)}</strong><div class="price-sub">$${mr.api_cost.always_usd_1k.toFixed(2)}</div></td>
        <td class="num"><strong>${fmtYen(mr.api_cost.cond_jpy_1k)}</strong> / ${fmtYen(mr.api_cost.cond_opt_jpy_1k)}<div class="price-sub">$${mr.api_cost.cond_usd_1k.toFixed(2)} / $${mr.api_cost.cond_opt_usd_1k.toFixed(2)}</div>${mCond27}</td>
        <td class="num">${pr ? `<strong>${fmtYen(pr.api_cost.always_jpy_1k)}</strong><div class="price-sub">$${pr.api_cost.always_usd_1k.toFixed(2)}</div>` : "—"}</td>
        <td class="num">${pr ? `<strong>${fmtYen(pr.api_cost.cond_jpy_1k)}</strong> / ${fmtYen(pr.api_cost.cond_opt_jpy_1k)}<div class="price-sub">$${pr.api_cost.cond_usd_1k.toFixed(2)} / $${pr.api_cost.cond_opt_usd_1k.toFixed(2)}</div>${pCond27}` : "—"}</td>
      </tr>`;
  }).join("");
  setHtml("ov-pricing-tbody", priceRows);
}

// ==========================================================================
// 2-B. ADAPTIVE HYBRID VERIFICATION & CODEX DOWNLOAD HANDLERS
// ==========================================================================
let activeAdapMode = "m_dir";

function renderAdaptiveHybrid() {
  const ah = DATA && DATA.adaptive_hybrid;
  if (!ah) return;

  const slider = $("ov-adap-slider");
  const readout = $("ov-adap-slider-readout");
  const chk2027 = $("ov-adap-2027-chk");

  function renderSim() {
    const isParts = activeAdapMode === "p_dir";
    const thrs = isParts ? ah.parts_thrs : ah.model_thrs;
    const rows = isParts ? ah.parts_rows : ah.model_rows;
    if (!slider || !rows || !rows.length) return;

    const maxIdx = thrs.length - 1;
    if (Number(slider.max) !== maxIdx) {
      slider.max = String(maxIdx);
      slider.value = String(isParts ? 2 : 3); // default: Parts m<0.020 (32.5%), Model m<0.015 (26%)
    }
    const idx = Math.min(maxIdx, Math.max(0, Number(slider.value)));
    const thr = thrs[idx];
    const use2027 = Boolean(chk2027 && chk2027.checked);

    const samplePt = isParts
      ? rows[0].sweep[idx]
      : (activeAdapMode === "m_suit" ? rows[0].sweep_suit[idx] : rows[0].sweep_dir[idx]);
    const thrLabel = thr <= 0 ? "呼出なし（埋込単独 0%）" : (thr >= 1 ? "全件呼出（VLM単独 100%）" : `margin < ${thr}（呼出率 ${samplePt.call_pct.toFixed(1)}%）`);
    if (readout) readout.textContent = thrLabel;

    const baseTop1 = isParts ? 80.0 : 86.0;
    const baseAuc = isParts ? 0.855 : 0.723;
    const baseRow = `
      <tr style="background:var(--surface-alt);">
        <td>${vendorPill("vec")} <strong>${isParts ? "P-Step 5" : "Step 7"} 埋め込み単独ベースライン</strong></td>
        <td class="num"><strong>${baseTop1.toFixed(1)}%</strong></td>
        <td class="num">—</td>
        <td class="num">${baseAuc.toFixed(3)}<div class="price-sub">ベクトル単独</div></td>
        <td class="num"><strong>¥0</strong><div class="price-sub">API呼出なし</div></td>
        <td class="num">${isParts ? "0.08s" : "0.09s"}</td>
      </tr>`;

    const bodyRows = rows.map((r) => {
      const pt = isParts ? r.sweep[idx] : (activeAdapMode === "m_suit" ? r.sweep_suit[idx] : r.sweep_dir[idx]);
      const jStd = use2027 ? pt.jpy_2027 : pt.jpy_std;
      const jOpt = use2027 ? pt.jpy_opt_2027 : pt.jpy_opt;
      const delta = pt.top1 - baseTop1;
      const deltaColor = delta > 0 ? "var(--emerald)" : (delta < 0 ? "var(--vermilion)" : "var(--ink-muted)");
      const isHi = r.key === "gemini-4-carbon-medium" || r.key === "gemini-4-neon-medium" || r.key === "gemini-4-hydrogen-medium";
      return `
        <tr class="${isHi ? "highlight-row" : ""}">
          <td>${vendorPill(r.vendor)} <strong>${esc(r.display_name)}</strong> <span class="model-id-code">${esc(r.api_model_id)}</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(pt.top1)}">${pt.top1.toFixed(1)}%</span> <span style="font-size:0.74rem;font-weight:700;color:${deltaColor};">${fmtDelta(delta)}</span></td>
          <td class="num">+${pt.fix} / −${pt.brk}<div class="price-sub">p=${pt.mcnemar_p.toFixed(3)}</div></td>
          <td class="num"><strong>${pt.auroc.toFixed(3)}</strong><div class="price-sub">棄却 ${pt.unk_rej}/20 · 誤棄却 ${pt.k_fp}</div></td>
          <td class="num"><strong>${fmtYen(jStd)}</strong> / ${fmtYen(jOpt)}</td>
          <td class="num">${pt.sec_gpu.toFixed(2)}s</td>
        </tr>`;
    }).join("");
    setHtml("ov-adap-sim-tbody", baseRow + bodyRows);
  }

  document.querySelectorAll("[data-adap-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-adap-mode]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeAdapMode = btn.dataset.adapMode;
      if (slider) slider.value = activeAdapMode === "p_dir" ? "2" : "3";
      renderSim();
    });
  });
  slider?.addEventListener("input", renderSim);
  chk2027?.addEventListener("change", renderSim);
  renderSim();

  // Model-ID Strategy Comparison Matrix
  const matRows = (ah.model_rows || []).map((r) => {
    const isHi = r.key === "gemini-4-carbon-medium" || r.key === "gemini-4-neon-medium" || r.key === "gemini-4-hydrogen-medium" || r.key === "gemini-3.8-flash-tiered";
    return `
      <tr class="${isHi ? "highlight-row" : ""}">
        <td>${vendorPill(r.vendor)} <strong>${esc(r.display_name)}</strong><div class="price-sub">${esc(r.api_model_id)}</div></td>
        <td class="num">${r.always.top1.toFixed(1)}%<div class="price-sub">${fmtYen(r.always.jpy_std)}</div></td>
        <td class="num"><strong>${r.m125_dir.top1.toFixed(1)}%</strong><div class="price-sub">+${r.m125_dir.fix}/−${r.m125_dir.brk} · ${fmtYen(r.m125_dir.jpy_std)}</div></td>
        <td class="num"><strong>${r.m15_suit.top1.toFixed(1)}%</strong><div class="price-sub">+${r.m15_suit.fix}/−${r.m15_suit.brk} · ${fmtYen(r.m15_suit.jpy_std)}</div></td>
        <td class="num">${r.oof_dir.toFixed(1)}% / <strong>${r.oof_suit.toFixed(1)}%</strong></td>
        <td class="num"><strong>${r.open2d_suit.top1.toFixed(1)}%</strong> · ${r.open2d_suit.auroc.toFixed(3)}<div class="price-sub">棄却 ${r.open2d_suit.unk_rej}/20 · 誤棄却 ${r.open2d_suit.k_fp}</div></td>
        <td class="num"><strong>${fmtYen(r.open2d_suit.jpy_std)}</strong> / ${fmtYen(r.open2d_suit.jpy_opt)}</td>
      </tr>`;
  }).join("");
  setHtml("ov-adap-matrix-tbody", matRows);

  // 2-Stage VLM Cascades Table (Model-ID + Parts-ID)
  const cModel = (ah.cascades_model || []).map((c) => `
    <tr class="${c.top1 >= 90 ? "highlight-row" : ""}">
      <td><strong>型番</strong><div class="price-sub">${esc(c.gate)}</div></td>
      <td>${esc(c.route)}<div class="price-sub">${esc(c.rule)} · 期待 ${c.sec_gpu.toFixed(1)}s</div></td>
      <td class="num">${c.s1_pct.toFixed(0)}% / ${c.s2_pct.toFixed(0)}%</td>
      <td class="num"><strong>${c.top1.toFixed(1)}%</strong><div class="price-sub">+${c.fix}/−${c.brk} (p=${c.mcnemar_p.toFixed(3)})</div></td>
      <td class="num">${c.auroc.toFixed(3)}<div class="price-sub">棄却 ${c.unk_rej}/20</div></td>
      <td class="num"><strong>${fmtYen(c.jpy_std)}</strong> / ${fmtYen(c.jpy_opt)}</td>
      <td class="num">${fmtYen(c.jpy_2027)}</td>
    </tr>`).join("");
  const cParts = (ah.cascades_parts || []).map((c) => `
    <tr class="${c.top1 >= 87 ? "highlight-row" : ""}">
      <td><strong>部品</strong><div class="price-sub">${esc(c.gate)}</div></td>
      <td>${esc(c.route)}<div class="price-sub">直接採用 · 期待 ${c.sec_gpu.toFixed(1)}s</div></td>
      <td class="num">${c.s1_pct.toFixed(1)}% / ${c.s2_pct.toFixed(1)}%</td>
      <td class="num"><strong>${c.top1.toFixed(1)}%</strong><div class="price-sub">+${c.fix}/−${c.brk} (p=${c.mcnemar_p.toFixed(3)})</div></td>
      <td class="num">${c.auroc.toFixed(3)}<div class="price-sub">棄却 ${c.unk_rej}/20</div></td>
      <td class="num"><strong>${fmtYen(c.jpy_std)}</strong> / ${fmtYen(c.jpy_opt)}</td>
      <td class="num">${fmtYen(c.jpy_2027)}</td>
    </tr>`).join("");
  setHtml("ov-adap-cascade-tbody", cModel + cParts);
}

function setupDownloadButtons() {
  const liveBtn = $("btn-export-live-zip");
  const liveStatus = $("live-export-status");
  if (liveBtn) {
    liveBtn.addEventListener("click", async () => {
      if (typeof window.__EXPORT_DECRYPTED_REPORT_ZIP__ !== "function") {
        if (liveStatus) {
          liveStatus.style.color = "var(--amber)";
          liveStatus.textContent = "※暗号化公開ページ（GitHub Pages）上でログイン後に即時ZIP保存できます。";
        }
        return;
      }
      liveBtn.disabled = true;
      const orig = liveBtn.textContent;
      liveBtn.textContent = "ZIP生成中...";
      try {
        await window.__EXPORT_DECRYPTED_REPORT_ZIP__((msg) => {
          if (liveStatus) {
            liveStatus.style.color = "var(--cobalt)";
            liveStatus.textContent = msg;
          }
        });
        if (liveStatus) liveStatus.style.color = "var(--emerald)";
      } catch (err) {
        if (liveStatus) {
          liveStatus.style.color = "var(--vermilion)";
          liveStatus.textContent = `エラー: ${err.message}`;
        }
      } finally {
        liveBtn.disabled = false;
        liveBtn.textContent = orig;
      }
    });
  }

  document.querySelectorAll(".dl-pack-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const encUrl = btn.dataset.encUrl;
      const saveName = btn.dataset.saveName;
      const statusEl = btn.parentElement.querySelector(".dl-status");
      if (typeof window.__DOWNLOAD_ENCRYPTED_FILE__ !== "function") {
        if (statusEl) {
          statusEl.style.color = "var(--amber)";
          statusEl.textContent = "※暗号化公開ページ（GitHub Pages）上でログイン後に復号ダウンロードできます。";
        }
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

function buildCostParetoSVG(rows, opts) {
  const {
    W = 820, H = 310, yMin = 65, yMax = 96,
    baseVal, baseLabel, ceilingVal, ceilingLabel,
    getY, getY2, y2Label, formatY2, getCost, ariaLabel,
  } = opts;
  const padL = 50, padR = 26, padT = 26, padB = 42;
  const minLog = Math.log10(15);
  const maxLog = Math.log10(2600);
  const xOf = (yen) => padL + ((Math.log10(Math.max(18, yen)) - minLog) / (maxLog - minLog)) * (W - padL - padR);
  const yOf = (v) => H - padB - ((v - yMin) / (yMax - yMin)) * (H - padT - padB);

  let grid = "";
  for (let v = Math.ceil(yMin / 5) * 5; v <= yMax; v += 5) {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e4e2da" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  }
  [[18, "¥0(自前)"], [50, "¥50"], [100, "¥100"], [250, "¥250"], [500, "¥500"], [1000, "¥1,000"], [2000, "¥2,000"]].forEach(([yen, lbl]) => {
    const x = xOf(yen);
    grid += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#efede7"/>`;
    grid += `<text x="${x.toFixed(1)}" y="${H - padB + 16}" text-anchor="middle" font-size="9.5" fill="#5b6673" font-family="IBM Plex Mono">${lbl}</text>`;
  });

  const approxW = (str, fs = 9.6) => {
    let w = 0;
    for (const ch of str) w += ch.charCodeAt(0) > 127 ? fs * 1.04 : fs * 0.62;
    return w + 8;
  };

  // Baseline & Ceiling horizontal guides
  const yBase = yOf(baseVal);
  const yCeil = yOf(ceilingVal);
  const baseLabelW = approxW(baseLabel, 9.5);
  const ceilLabelW = approxW(ceilingLabel, 9.5);
  let guides = `
    <line x1="${padL}" y1="${yBase.toFixed(1)}" x2="${W - padR}" y2="${yBase.toFixed(1)}" stroke="#c81e1e" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.65"/>
    <text x="${W - padR - 4}" y="${(yBase + 12).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#c81e1e" font-family="IBM Plex Mono" paint-order="stroke" stroke="#fff" stroke-width="3">${esc(baseLabel)}</text>
    <line x1="${padL}" y1="${yCeil.toFixed(1)}" x2="${W - padR}" y2="${yCeil.toFixed(1)}" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.55"/>
    <text x="${W - padR - 4}" y="${(yCeil - 5).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#0f766e" font-family="IBM Plex Mono" paint-order="stroke" stroke="#fff" stroke-width="3">${esc(ceilingLabel)}</text>`;

  // Points (baseline + 9 models)
  const pts = [
    { key: "baseline", label: "ベクトル単体", cost: 18, val: baseVal, val2: null, col: "#334155" },
    ...rows.map((r) => ({
      key: r.key,
      label: MODEL_SHORT[r.key] || r.display_name,
      cost: getCost(r),
      val: getY(r),
      val2: getY2 ? getY2(r) : null,
      col: MODEL_COLORS[r.key] || "#1d4ed8",
    })),
  ].map((p) => ({
    ...p,
    cx: xOf(p.cost),
    cy: yOf(Math.max(yMin, Math.min(yMax, p.val))),
    text: `${p.label} ${p.val.toFixed(1)}%${p.val2 != null ? ` (${y2Label || ""}${formatY2 ? formatY2(p.val2) : `${p.val2.toFixed(1)}%`})` : ""}`,
  }));

  // Pareto frontier on primary metric
  const sortedByCost = [...pts].sort((a, b) => a.cost - b.cost);
  const frontier = [];
  let bestSoFar = -1;
  for (const p of sortedByCost) {
    if (p.val > bestSoFar) {
      frontier.push(p);
      bestSoFar = p.val;
    }
  }
  const frontierPoly = frontier.map((p) => `${p.cx.toFixed(1)},${p.cy.toFixed(1)}`).join(" ");

  // 2D bounding-box collision-avoidance solver for labels
  const boxOverlap = (a, b) => {
    const ox = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
    const oy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    return ox * oy;
  };
  const labelBoxes = [
    { x1: W - padR - 4 - baseLabelW, y1: yBase + 1, x2: W - padR, y2: yBase + 15 },
    { x1: W - padR - 4 - ceilLabelW, y1: yCeil - 16, x2: W - padR, y2: yCeil - 2 },
  ];
  const dotBoxes = pts.map((p) => ({ x1: p.cx - 8, y1: p.cy - 8, x2: p.cx + 8, y2: p.cy + 8 }));

  const candidates = [
    [9, 3, "start"],
    [-9, 3, "end"],
    [8, -10, "start"],
    [-8, -10, "end"],
    [8, 16, "start"],
    [-8, 16, "end"],
    [0, -12, "middle"],
    [0, 18, "middle"],
    [10, -23, "start"],
    [-10, -23, "end"],
    [10, 28, "start"],
    [-10, 28, "end"],
    [0, -25, "middle"],
    [0, 31, "middle"],
    [-14, -36, "end"],
    [14, -36, "start"],
    [-14, 41, "end"],
    [14, 41, "start"],
    [0, -39, "middle"],
    [0, 44, "middle"],
  ];

  const order = [...pts].sort((a, b) => (b.val - a.val) || (a.cost - b.cost));
  const placedLabels = [];
  for (const p of order) {
    const tw = approxW(p.text, 9.5);
    const th = 13;
    let best = null;
    for (let idx = 0; idx < candidates.length; idx++) {
      const [dx, dy, anchor] = candidates[idx];
      const tx = p.cx + dx;
      const ty = p.cy + dy;
      const x1 = anchor === "start" ? tx - 2 : anchor === "end" ? tx - tw + 2 : tx - tw / 2;
      const x2 = x1 + tw;
      const y1 = ty - 10;
      const y2 = y1 + th;
      const box = { x1, y1, x2, y2 };

      let score = idx * 3 + Math.hypot(dx, dy - 3) * 0.4;
      if (x1 < padL + 2 || x2 > W - padR - 2 || y1 < padT - 6 || y2 > H - padB - 2) score += 100000;
      for (const lb of labelBoxes) {
        const ov = boxOverlap(box, lb);
        if (ov > 0) score += 5000 + ov * 50;
      }
      for (const db of dotBoxes) {
        const ov = boxOverlap(box, db);
        if (ov > 0) score += 1500 + ov * 20;
      }
      if (!best || score < best.score) best = { tx, ty, anchor, box, dx, dy, score };
    }
    labelBoxes.push(best.box);
    placedLabels.push({ p, ...best });
  }

  const connectorsSvg = placedLabels.map(({ p, tx, ty, anchor, dx, dy }) => {
    const dist = Math.hypot(dx, dy - 3);
    if (dist <= 16) return "";
    const lx = anchor === "start" ? tx - 2 : anchor === "end" ? tx + 2 : tx;
    const ly = ty - 3;
    return `<line x1="${p.cx.toFixed(1)}" y1="${p.cy.toFixed(1)}" x2="${lx.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="#94a3b8" stroke-width="0.9" opacity="0.75"/>`;
  }).join("");

  const dotsSvg = pts.map((p) =>
    `<circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="5.6" fill="${p.col}" stroke="#fff" stroke-width="1.6"/>`
  ).join("");

  const labelsSvg = placedLabels.map(({ p, tx, ty, anchor }) =>
    `<text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="${anchor}" font-size="9.5" font-weight="700" fill="#14171a" paint-order="stroke" stroke="#ffffff" stroke-width="3.2" stroke-linejoin="round">${esc(p.text)}</text>`
  ).join("");

  return `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="${esc(ariaLabel)}">
      ${grid}
      ${guides}
      <polyline points="${frontierPoly}" fill="none" stroke="#1d4ed8" stroke-width="1.6" stroke-dasharray="4,3" opacity="0.5"/>
      ${connectorsSvg}
      ${dotsSvg}
      ${labelsSvg}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#5b6673">1,000件あたり条件付き公式API費用（円・対数スケール、左上ほど高コスパ）</text>
    </svg>`;
}

function renderOverviewScatter() {
  const mm = DATA && DATA.multimodel_vlm;
  const wrap = $("ov-scatter-svg-wrap");
  if (!mm || !wrap) return;
  if (activeOvScatter === "model") {
    wrap.innerHTML = buildCostParetoSVG(mm.model_id_rows, {
      W: 880, H: 310, yMin: 70, yMax: 98,
      baseVal: 86.0, baseLabel: "Step 7 ベクトル単体 = 86.0% (¥0)",
      ceilingVal: 96.0, ceilingLabel: "候補再現率上限 = 96.0%",
      getY: (r) => r.suit_switch.top1,
      getY2: (r) => r.cond_margin.top1,
      y2Label: "条件",
      formatY2: (v) => `${v.toFixed(1)}%`,
      getCost: (r) => r.api_cost.cond_jpy_1k,
      ariaLabel: "型番識別 9モデル精度対公式API費用",
    });
  } else {
    wrap.innerHTML = buildCostParetoSVG(mm.parts_id_rows, {
      W: 880, H: 310, yMin: 74, yMax: 92,
      baseVal: 80.0, baseLabel: "P-Step 5 ベクトル単体 = 80.0% (¥0)",
      ceilingVal: 90.0, ceilingLabel: "候補再現率上限 = 90.0%",
      getY: (r) => r.cond_margin.top1,
      getY2: (r) => r.open_set.auroc,
      y2Label: "AUC ",
      formatY2: (v) => v.toFixed(3),
      getCost: (r) => r.api_cost.cond_jpy_1k,
      ariaLabel: "部品識別 9モデル精度対公式API費用",
    });
  }
}

// ==========================================================================
// 3. TAB 2: MODEL-NUMBER IDENTIFICATION (完成品 100製品)
// ==========================================================================
function renderSummaryKPIs() {
  const base = DATA.ablation[0];
  const best = DATA.ablation[DATA.ablation.length - 1];
  const mRows = DATA.multimodel_vlm?.model_id_rows || [];
  const bestVlm = mRows.length ? mRows.reduce((a, b) => (b.suit_switch.top1 > a.suit_switch.top1 ? b : a), mRows[0]) : null;
  const bestAuc = mRows.length ? mRows.reduce((a, b) => (b.open_set.auroc > a.open_set.auroc ? b : a), mRows[0]) : null;
  const aucVec = DATA.open_set.combined_conf.auroc;

  setText("kpi-base-t1", `${base.top1.toFixed(1)}%`);
  setText("kpi-base-sub", `Top-3 ${base.top3.toFixed(1)}% ／ 実環境T3 ${base.tiers.T3_wild_bg.top1}%・高難度T4 ${base.tiers.T4_hard_deg.top1}%`);

  setHtml("kpi-best-t3", `${best.top1.toFixed(1)}% <span class="delta-badge">+${(best.top1 - base.top1).toFixed(1)} pt</span>`);
  setText("kpi-best-t3-sub", `Top-3 ${best.top3.toFixed(1)}% ／ Top-5 ${best.top5.toFixed(1)}%（候補再現率 96.0%）`);

  if (bestVlm) {
    setHtml("kpi-best-t1", `${bestVlm.suit_switch.top1.toFixed(1)}% <span class="delta-badge">+${(bestVlm.suit_switch.top1 - base.top1).toFixed(1)} pt</span>`);
    setText("kpi-best-sub", `${bestVlm.display_name} (${bestVlm.api_model_id}) 別機体ルール ／ 条件40% ${bestVlm.cond_margin.top1.toFixed(1)}%`);
  }
  if (bestAuc) {
    setText("kpi-auc", bestAuc.open_set.auroc.toFixed(3));
    setText("kpi-auc-sub", `ベクトル単体 ${aucVec.toFixed(3)} → ${bestAuc.display_name}（未登録 ${bestAuc.open_set.direct_unk_rejected}/20 棄却）`);
  }

  // Concise 5 takeaways
  const s2 = DATA.backbones.find((b) => b.key === "siglip2_b384");
  const s1 = DATA.backbones.find((b) => b.key === "siglip_b384");
  const cb = DATA.backbones.find((b) => b.key === "clip_vit_b32");
  const a4 = DATA.ablation.find((a) => a.key === "A4_ensemble");
  const a6 = DATA.ablation.find((a) => a.key === "A6_patch_rerank");
  const dp = DATA.dinov2_patch_discovery;
  const nf = DATA.neg_findings;

  if (s2 && s1 && cb) {
    setHtml("tk-1", `生画像1枚で <strong>SigLIP 2（${s2.top1}%）</strong>・<strong>SigLIP 1（${s1.top1}%）</strong>が CLIP（${cb.top1}%）を +20〜24pt 上回り、2系統融合で <strong>${a4 ? a4.top1 : 81}%</strong>。`);
  }
  if (nf) {
    setHtml("tk-2", `背景消去（rembg）は白装甲の欠損で <strong>${nf.pixel_rembg_siglip2.delta}pt 低下</strong>。自然画素を残す BBox クロップが全5モデル最良。`);
  }
  if (a6 && dp) {
    setHtml("tk-3", `DINOv2 はグローバル <strong>${dp.global_nobg}%</strong> → 前景パッチMaxSim <strong>${dp.patch_maxsim_nobg}%</strong>。上位12候補リランク限定で1枚 <strong>${a6.top1}%</strong>。`);
  }
  if (nf) {
    setHtml("tk-4", `正面・背面・斜めの3視点統合で <strong>Top-1 ${best.top1}% / Top-3 ${best.top3}%</strong>。平均中心化 CSLS は ${nf.csls_centering_3v.delta}pt 低下のため不採用。`);
  }
  if (bestVlm) {
    setHtml("tk-5", `2.5 / 3.0 / 3.5-Lite は精度劣化。実用下限は <strong>gemini-3.8-flash</strong>（条件 88%）、標準推奨は <strong>${bestVlm.api_model_id}</strong>（別機体 ${bestVlm.suit_switch.top1.toFixed(1)}%・AUC ${bestVlm.open_set.auroc.toFixed(3)}）。`);
  }
  if (dp) {
    setText("dino-g-val", `${dp.global_nobg.toFixed(1)}%`);
    setText("dino-p-val", `${dp.patch_maxsim_nobg.toFixed(1)}%（+${(dp.patch_maxsim_nobg - dp.global_nobg).toFixed(1)}pt）`);
  }
}

function renderBackbones() {
  const sorted = [...DATA.backbones].sort((a, b) => b.top1 - a.top1);
  const barsEl = $("backbone-bars");
  if (barsEl) {
    barsEl.innerHTML = sorted.map((b) => {
      const barCls = FAMILY_BAR_CLASS[b.family] || "";
      return `
        <div class="bar-row">
          <div class="bar-label" title="${esc(b.method)}">${esc(b.method)}<small>${esc(b.family)}${b.dim ? ` · ${b.dim}d` : ""}</small></div>
          <div class="bar-track">
            <div class="bar-fill-top5" style="width:${b.top5}%"></div>
            <div class="bar-fill-top1 ${barCls}" style="width:${b.top1}%"></div>
          </div>
          <div class="bar-val">${b.top1.toFixed(1)}% <span>/ ${b.top5.toFixed(0)}%</span></div>
        </div>`;
    }).join("");
  }
  renderBackboneTable();
  renderParetoSVG(sorted);
}

function renderBackboneTable() {
  const tbody = $("backbone-tbody");
  if (!tbody) return;
  const rows = [...DATA.backbones].sort((a, b) => {
    const k = currentSort.key;
    const va = typeof a[k] === "string" ? a[k] : Number(a[k]);
    const vb = typeof b[k] === "string" ? b[k] : Number(b[k]);
    if (va < vb) return currentSort.asc ? -1 : 1;
    if (va > vb) return currentSort.asc ? 1 : -1;
    return 0;
  });
  const bestTop1 = Math.max(...rows.map((r) => r.top1));
  tbody.innerHTML = rows.map((r) => {
    const fcls = FAMILY_CLASS[r.family] || "";
    const t = r.tiers;
    return `
      <tr class="${r.top1 === bestTop1 ? "highlight-row" : ""}">
        <td><strong>${esc(r.method)}</strong></td>
        <td><span class="family-pill ${fcls}">${esc(r.family)}</span></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.mrr.toFixed(3)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose.top1)}">${t.T1_pose.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup.top1)}">${t.T2_closeup.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg.top1)}">${t.T3_wild_bg.top1.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg.top1)}">${t.T4_hard_deg.top1.toFixed(0)}%</span></td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${r.same_ms_wrong_grade}件</td>
        <td class="num">${r.latency_ms.toFixed(0)}</td>
      </tr>`;
  }).join("");
}

function setupTableSort() {
  document.querySelectorAll("#backbone-table th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.sort;
      if (currentSort.key === key) currentSort.asc = !currentSort.asc;
      else currentSort = { key, asc: key === "latency_ms" || key === "method" };
      renderBackboneTable();
    });
  });
}

function renderParetoSVG(models) {
  const wrap = $("pareto-svg-wrap");
  if (!wrap) return;
  const W = 500, H = 300, padL = 48, padR = 24, padT = 20, padB = 40;
  const minLog = Math.log10(4);
  const maxLog = Math.log10(Math.max(2200, ...models.map((m) => m.latency_ms * 1.6)));
  const xOf = (ms) => padL + ((Math.log10(Math.max(4, ms)) - minLog) / (maxLog - minLog)) * (W - padL - padR);
  const yOf = (acc) => H - padB - (acc / 100) * (H - padT - padB);
  const colorMap = { "自己教師ありViT": "#1d4ed8", "Vision-Language": "#0f766e", "教師ありCNN": "#b45309", "古典特徴量": "#64748b" };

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

  const frontier = [];
  let maxSoFar = -1;
  [...models].sort((a, b) => a.latency_ms - b.latency_ms).forEach((m) => {
    if (m.top1 > maxSoFar) { frontier.push(m); maxSoFar = m.top1; }
  });
  const polyPts = frontier.map((m) => `${xOf(m.latency_ms).toFixed(1)},${yOf(m.top1).toFixed(1)}`).join(" ");

  const placed = [];
  const dots = [...models].sort((a, b) => b.top1 - a.top1).map((m) => {
    const cx = xOf(m.latency_ms), cy = yOf(m.top1);
    const col = colorMap[m.family] || "#475569";
    const short = m.method.replace(/ \(ImageNet-1K\)| \(IN-22K\)| 空間カラーヒストグラム| 局所特徴点マッチング| \+ RANSAC 幾何照合| \(Global\)/g, "");
    const anchor = cx > W - 160 ? "end" : "start";
    const dx = anchor === "end" ? -9 : 9;
    let ly = cy + 3;
    for (const prev of placed) {
      if (Math.abs(prev.x - cx) < 120 && Math.abs(prev.y - ly) < 14) ly = prev.y + 14;
    }
    ly = Math.max(padT + 9, Math.min(H - padB - 6, ly));
    placed.push({ x: cx, y: ly });
    return `<g><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.5"/>
      <text x="${(cx + dx).toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" font-size="9.5" font-weight="600" fill="#14171a">${esc(short)}</text></g>`;
  }).join("");

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="精度対CPU速度パレート図">
    ${grid}<polyline points="${polyPts}" fill="none" stroke="#0f766e" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.6"/>${dots}
    <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#5b6673">1画像あたりCPU推論時間（ms・対数スケール）</text>
  </svg>`;
}

function renderAblation() {
  const steps = DATA.ablation;
  const W = 960, H = 280, padL = 50, padR = 24, padT = 24, padB = 58;
  const n = steps.length, colW = (W - padL - padR) / n;
  const yOf = (v) => H - padB - (v / 100) * (H - padT - padB);

  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });

  const t3Pts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.top3).toFixed(1)}`).join(" ");
  const bars = steps.map((s, i) => {
    const cx = padL + i * colW + colW / 2, bw = Math.min(54, colW * 0.56);
    const y1 = yOf(s.top1), h1 = H - padB - y1;
    const fill = i === n - 1 ? "#0f766e" : i === 0 ? "#64748b" : "#1d4ed8";
    const delta = i > 0 ? s.top1 - steps[i - 1].top1 : 0;
    const dTxt = i === 0 ? "基準" : `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;
    const [l1, l2] = (s.short_label || `${s.step}\n`).split("\n");
    return `<g>
      <rect x="${(cx - bw / 2).toFixed(1)}" y="${y1.toFixed(1)}" width="${bw.toFixed(1)}" height="${h1.toFixed(1)}" rx="3" fill="${fill}" opacity="${i === n - 1 ? 1 : 0.88}"/>
      <text x="${cx.toFixed(1)}" y="${(y1 - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${s.top1.toFixed(1)}%</text>
      <text x="${cx.toFixed(1)}" y="${(y1 + 16).toFixed(1)}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#fff" font-family="IBM Plex Mono">${dTxt}</text>
      <text x="${cx.toFixed(1)}" y="${H - padB + 17}" text-anchor="middle" font-size="10" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${esc(l1)}</text>
      <text x="${cx.toFixed(1)}" y="${H - padB + 33}" text-anchor="middle" font-size="10" fill="#5b6673">${esc(l2 || "")}</text>
    </g>`;
  }).join("");
  const t3Dots = steps.map((s, i) => `<circle cx="${(padL + i * colW + colW / 2).toFixed(1)}" cy="${yOf(s.top3).toFixed(1)}" r="3.8" fill="#0f766e" stroke="#fff" stroke-width="1.4"/>`).join("");

  setHtml("ablation-chart-wrap", `
    <div class="legend-row">
      <span><i class="legend-dot" style="background:#1d4ed8"></i>棒：Top-1 正解率（バー内は前段比）</span>
      <span><i class="legend-dot" style="background:#0f766e"></i>破線：Top-3 候補内正解率 ／ 最終 Step 7</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="8段階累積アブレーション">
      ${grid}${bars}<polyline points="${t3Pts}" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="4,3"/>${t3Dots}
    </svg>`);

  setHtml("ablation-tbody", steps.map((s, i) => {
    const dHtml = i === 0 ? `<span style="color:var(--ink-muted)">—</span>` : fmtDelta(s.top1 - steps[i - 1].top1, 1);
    return `
      <tr class="${i === n - 1 ? "highlight-row" : ""}">
        <td class="num"><strong>${esc(s.step)}</strong></td>
        <td><strong>${esc(s.method)}</strong><div class="price-sub">${esc(s.desc)}</div></td>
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
  }).join(""));

  setHtml("bg-impact-wrap", `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead><tr><th>モデル</th><th class="num">生画像</th><th class="num">rembg消去</th><th class="num">BBoxクロップ</th><th class="num">T3 (生→BBox)</th></tr></thead>
        <tbody>${DATA.bg_impact.map((r) => `
          <tr>
            <td><strong>${esc(r.model)}</strong></td>
            <td class="num">${r.raw.toFixed(1)}%</td>
            <td class="num">${r.nobg.toFixed(1)}% ${fmtDelta(r.nobg - r.raw, 1)}</td>
            <td class="num"><strong>${r.crop.toFixed(1)}%</strong> ${fmtDelta(r.crop - r.raw, 1)}</td>
            <td class="num">${r.raw_t3.toFixed(0)}% → <strong>${r.crop_t3.toFixed(0)}%</strong></td>
          </tr>`).join("")}
        </tbody>
      </table>
    </div>`);

  setHtml("multiview-table-wrap", `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead><tr><th>登録・集約方式</th><th class="num">Top-1</th><th class="num">Top-3</th><th class="num">T3</th><th class="num">T4</th></tr></thead>
        <tbody>${DATA.multiview_comparison.map((m, idx) => `
          <tr class="${idx === DATA.multiview_comparison.length - 1 ? "highlight-row" : ""}">
            <td>${esc(m.mode)}</td>
            <td class="num"><strong>${m.top1.toFixed(1)}%</strong></td>
            <td class="num">${m.top3.toFixed(1)}%</td>
            <td class="num">${m.t3.toFixed(0)}%</td>
            <td class="num">${m.t4.toFixed(0)}%</td>
          </tr>`).join("")}
        </tbody>
      </table>
    </div>`);
}

function renderVlmBenchmark() {
  const mm = DATA && DATA.multimodel_vlm;
  if (!mm || !mm.model_id_rows) return;
  const rows = mm.model_id_rows;
  const step7 = DATA.ablation[DATA.ablation.length - 1];

  const baseTr = `
    <tr style="background:var(--surface-alt);">
      <td>${vendorPill("vec")} <strong>Step 7 ベクトル単体（候補元）</strong><div class="price-sub">Top-3 94.0% / 候補再現率 96.0%</div></td>
      <td class="num"><strong>${step7.top1.toFixed(1)}%</strong></td>
      <td class="num">—</td>
      <td class="num">—</td>
      <td class="num"><span class="heat-cell" style="${heatStyle(step7.tiers.T1_pose.top1)}">${step7.tiers.T1_pose.top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(step7.tiers.T2_closeup.top1)}">${step7.tiers.T2_closeup.top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(step7.tiers.T3_wild_bg.top1)}">${step7.tiers.T3_wild_bg.top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(step7.tiers.T4_hard_deg.top1)}">${step7.tiers.T4_hard_deg.top1.toFixed(0)}%</span></td>
      <td class="num">${step7.hard_group_top1.toFixed(1)}%<div class="price-sub">異G誤 ${step7.same_ms_wrong_grade}件</div></td>
      <td class="num">0.723<div class="price-sub">ベクトル</div></td>
      <td class="num">7.2s</td>
      <td class="num"><strong>¥0</strong></td>
    </tr>`;

  const vlmTrs = rows.map((r) => {
    const t = r.cond_margin.tiers;
    const isHi = r.key === "gemini-4-neon-medium" || r.key === "gemini-4-hydrogen-medium" || r.key === "gemini-4-carbon-medium";
    const isBad = r.always.top1 < 70;
    const c27 = r.api_cost.cond_jpy_1k_2027 ? `<div class="price-sub" style="color:var(--amber);">2027/1〜 ${fmtYen(r.api_cost.cond_jpy_1k_2027)}</div>` : "";
    return `
      <tr class="${isHi ? "highlight-row" : ""}" style="${isBad ? "background:#fff8f8;" : ""}">
        <td>${modelCellHtml(r)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(r.always.top1)}">${r.always.top1.toFixed(1)}%</span></td>
        <td class="num"><strong>${r.cond_margin.top1.toFixed(1)}%</strong><div class="price-sub">+${r.cond_margin.fixes}/-${r.cond_margin.breaks}</div></td>
        <td class="num"><strong>${r.suit_switch.top1.toFixed(1)}%</strong><div class="price-sub">+${r.suit_switch.fixes}/-${r.suit_switch.breaks}</div></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose)}">${t.T1_pose.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup)}">${t.T2_closeup.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg)}">${t.T3_wild_bg.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg)}">${t.T4_hard_deg.toFixed(0)}%</span></td>
        <td class="num">${r.always.hard_group_top1.toFixed(1)}%<div class="price-sub">異G誤 ${r.always.same_ms_wrong_grade}件</div></td>
        <td class="num"><strong>${r.open_set.auroc.toFixed(3)}</strong><div class="price-sub">${r.open_set.direct_unk_rejected}/20 棄却</div></td>
        <td class="num">${fmtSec(r.measured_sec_per_query)}</td>
        <td class="num"><strong>${fmtYen(r.api_cost.cond_jpy_1k)}</strong> / ${fmtYen(r.api_cost.always_jpy_1k)}${c27}</td>
      </tr>`;
  }).join("");
  setHtml("vlm-tbody", baseTr + vlmTrs);

  const svgWrap = $("vlm-cost-svg-wrap");
  if (svgWrap) {
    svgWrap.innerHTML = buildCostParetoSVG(rows, {
      W: 540, H: 280, yMin: 70, yMax: 98,
      baseVal: 86.0, baseLabel: "Step 7 = 86.0%",
      ceilingVal: 96.0, ceilingLabel: "候補上限 = 96.0%",
      getY: (r) => r.suit_switch.top1,
      getY2: null,
      getCost: (r) => r.api_cost.cond_jpy_1k,
      ariaLabel: "型番識別 9モデル精度対API費用",
    });
  }

  const mMap = Object.fromEntries(rows.map((r) => [r.key, r]));
  const neon = mMap["gemini-4-neon-medium"];
  const hyd = mMap["gemini-4-hydrogen-medium"];
  const carb = mMap["gemini-4-carbon-medium"];
  const f38 = mMap["gemini-3.8-flash-tiered"];
  setHtml("m-vlm-summary-box", `
    <strong>型番識別 9モデル再計測の要点：</strong>
    <ul class="compact-bullets" style="margin-top:4px;">
      <li><strong>最高到達</strong>：<code>gemini-4-carbon</code> が全9モデル中唯一単体で Step 7 超え（<strong>${carb ? carb.always.top1.toFixed(1) : "--"}%</strong>）・条件40% <strong>${carb ? carb.cond_margin.top1.toFixed(1) : "--"}%</strong>・未知 AUROC <strong>${carb ? carb.open_set.auroc.toFixed(3) : "--"}（20/20完全棄却）</strong>。</li>
      <li><strong>リアルタイム標準推奨</strong>：<code>gemini-4-neon</code> が別機体 <strong>${neon ? neon.suit_switch.top1.toFixed(1) : "--"}%</strong>・未知 AUROC <strong>${neon ? neon.open_set.auroc.toFixed(3) : "--"}（${neon ? neon.open_set.direct_unk_rejected : "--"}/20）</strong>を Carbon 比約3倍高速・35%安価に達成。</li>
      <li><strong>低遅延＆世代境界</strong>：<code>gemini-4-hydrogen</code>（別機体 ${hyd ? hyd.suit_switch.top1.toFixed(1) : "--"}%・${hyd ? fmtYen(hyd.api_cost.cond_jpy_1k) : "--"}/1k・${hyd ? fmtSec(hyd.measured_sec_per_query) : "--"}）が長期最安主力。実用下限は <code>gemini-3.8-flash</code>（条件 ${f38 ? f38.cond_margin.top1.toFixed(1) : "--"}%）。</li>
    </ul>`);
}

function renderClaudeRerank() {
  const cr = DATA && DATA.claude_rerank;
  if (!cr || !cr.rows || !cr.rows.length) return;
  const rows = cr.rows;
  const tbody = $("claude-rerank-tbody");
  if (tbody) {
    const pt = cr.published_step7_tiers || {};
    const baselineRow = `
      <tr style="background:var(--surface-alt);">
        <td>${vendorPill("vec")} <strong>公開 Step 7（候補元・再現率 ${cr.candidate_recall}%）</strong></td>
        <td class="num"><strong>${cr.published_step7_top1.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T1_pose || 92)}">${(pt.T1_pose || 92).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T2_closeup || 96)}">${(pt.T2_closeup || 96).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T3_wild_bg || 84)}">${(pt.T3_wild_bg || 84).toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(pt.T4_hard_deg || 72)}">${(pt.T4_hard_deg || 72).toFixed(0)}%</span></td>
        <td class="num"><strong>82.5%</strong></td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">7.2s</td>
        <td class="num">—</td>
        <td class="num"><strong>¥0</strong></td>
      </tr>`;
    const modelPill = { opus: "vl", sonnet: "ssl", haiku: "cnn" };
    const cfgRows = rows.map((r) => {
      const isBest = r.key === "opus-max" || r.key === "sonnet-high" || r.key === "sonnet-xhigh";
      const t = r.tiers || {};
      const pStr = r.mcnemar_p < 0.001 ? "<0.001" : r.mcnemar_p.toFixed(3);
      return `
        <tr class="${isBest ? "highlight-row" : ""}">
          <td>
            <span class="family-pill ${modelPill[r.model] || ""}">${esc(r.model_label)}</span>
            <strong style="margin-left:4px;font-family:var(--font-mono);">${esc(r.effort)}</strong>
            ${r.api_model_id ? `<div><span class="model-id-code">${esc(r.api_model_id)}</span></div>` : ""}
          </td>
          <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T1_pose || 0)}">${(t.T1_pose || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T2_closeup || 0)}">${(t.T2_closeup || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T3_wild_bg || 0)}">${(t.T3_wild_bg || 0).toFixed(0)}%</span></td>
          <td class="num"><span class="heat-cell" style="${heatStyle(t.T4_hard_deg || 0)}">${(t.T4_hard_deg || 0).toFixed(0)}%</span></td>
          <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
          <td class="num">+${r.fixes}/-${r.breaks}<div class="price-sub">p=${pStr}</div></td>
          <td class="num">${r.hybrid_high_conf}%</td>
          <td class="num"><strong>${r.suit_switch}%</strong><div class="price-sub">Oracle ${r.oracle}%</div></td>
          <td class="num">${r.wall_s_per_q.toFixed(1)}s</td>
          <td class="num">${r.thinking_tokens.toLocaleString()}</td>
          <td class="num"><strong>$${r.cost_usd_1k.toFixed(2)}</strong><div class="price-sub">約¥${r.cost_jpy_1k.toLocaleString()}</div></td>
        </tr>`;
    }).join("");
    tbody.innerHTML = baselineRow + cfgRows;
  }

  const svgWrap = $("claude-effort-svg-wrap");
  if (svgWrap) {
    const W = 540, H = 220, padL = 44, padR = 128, padT = 18, padB = 30;
    const efforts = ["low", "medium", "high", "xhigh", "max"];
    const xOf = (idx) => padL + (idx / (efforts.length - 1)) * (W - padL - padR);
    const yOf = (val) => padT + ((95 - val) / 60) * (H - padT - padB);
    const series = [
      { label: "Opus 5.5 単体", color: "#1d4ed8", dash: "", pts: rows.filter((r) => r.model === "opus") },
      { label: "Sonnet 5.5 単体", color: "#059669", dash: "", pts: rows.filter((r) => r.model === "sonnet") },
      { label: "Sonnet 5.5 別機体", color: "#059669", dash: "5,4", field: "suit_switch", pts: rows.filter((r) => r.model === "sonnet") },
      { label: "Haiku 5.5 単体", color: "#d97706", dash: "", pts: rows.filter((r) => r.model === "haiku") },
    ];
    const gridSvg = [40, 55, 70, 86, 90].map((yv) => {
      const y = yOf(yv), isBase = yv === 86;
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${isBase ? "#c81e1e" : "#e5e3dc"}" ${isBase ? 'stroke-dasharray="5,4"' : ""}/>
              <text x="${padL - 6}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="${isBase ? "#c81e1e" : "#5b6673"}" font-family="IBM Plex Mono">${yv}%</text>`;
    }).join("");
    const xSvg = efforts.map((ef, i) => `<text x="${xOf(i)}" y="${H - 10}" text-anchor="middle" font-size="10" font-weight="600" fill="#374151" font-family="IBM Plex Mono">${ef}</text>`).join("");
    const linesSvg = series.map((s) => {
      const coords = s.pts.map((r) => ({ x: xOf(efforts.indexOf(r.effort)), y: yOf(s.field ? r[s.field] : r.top1) }));
      const d = coords.map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
      const dots = coords.map((c) => `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.4" fill="${s.color}" stroke="#fff" stroke-width="1.2"/>`).join("");
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>${dots}`;
    }).join("");
    const leg = [{ label: "Step 7 (86%)", color: "#c81e1e", dash: "5,4" }, ...series].map((item, idx) => {
      const y = padT + 14 + idx * 20, x = W - padR + 10;
      return `<line x1="${x}" y1="${y}" x2="${x + 16}" y2="${y}" stroke="${item.color}" stroke-width="2" ${item.dash ? `stroke-dasharray="${item.dash}"` : ""}/>
              <text x="${x + 21}" y="${y + 3.5}" font-size="9.5" fill="#374151">${esc(item.label)}</text>`;
    }).join("");
    svgWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;background:var(--bg);border:1px solid var(--border);border-radius:6px;">${gridSvg}${xSvg}${linesSvg}${leg}</svg>`;
  }

  const compWrap = $("claude-complement-wrap");
  if (compWrap) {
    const ens = cr.ensembles || {};
    compWrap.innerHTML = `
      <ul class="compact-bullets">
        <li><strong>effort 増強の限界</strong>：単体最高は Opus 5.5 / max の <strong>83.0%</strong>（28s・$65/1k）。Sonnet 5.5 / max は 128K 上限到達で 76.0% へ低下、Haiku 5.5 は 42–50% で不向き。</li>
        <li><strong>破壊の7割は同機体異グレード</strong>：多数決でも Opus+Sonnet 10構成で <strong>${ens["opus+sonnet"]?.majority_vote_top1 ?? 82}%</strong> 止まり。「別機体変更のみ採用」で Sonnet 5.5 high が <strong>89.0%</strong>。</li>
        <li><strong>バージョン裏付け</strong>：${esc(cr.version_provenance || "12/3 定価および 12/6 モデル固定再検証で 78.0% 完全一致。")}</li>
      </ul>`;
  }
}

function renderContourBgStudy() {
  const study = DATA.contour_bg_study;
  const matWrap = $("contour-matrix-wrap");
  if (!study || !matWrap || !study.matrix_5x8) return;
  const cols = [
    { key: "raw", label: "①生画像" }, { key: "nobg", label: "②rembg" }, { key: "crop", label: "③BBox" },
    { key: "contour_line", label: "④赤輪郭" }, { key: "bbox_overlay", label: "⑤赤枠" },
    { key: "contour_dim_bg", label: "⑥輪郭+減光" }, { key: "dim_bg_noline", label: "⑦減光のみ" }, { key: "optical_halo", label: "⑧ハロー" },
  ];
  matWrap.innerHTML = `
    <div class="table-wrap" style="margin-bottom:0;">
      <table class="matrix8-table">
        <thead><tr><th>モデル</th>${cols.map((c) => `<th class="num">${c.label}</th>`).join("")}</tr></thead>
        <tbody>${study.matrix_5x8.map((r) => {
          const rawV = r.raw.top1, bestV = Math.max(...cols.map((c) => r[c.key].top1));
          return `<tr><td><strong>${esc(r.model)}</strong></td>${cols.map((c) => {
            const v = r[c.key].top1, isBest = v === bestV;
            const dStr = c.key === "raw" ? "" : `<div class="price-sub">${fmtDelta(v - rawV, 1)}</div>`;
            return `<td class="num" style="${isBest ? "background:var(--emerald-soft);" : ""}">${isBest ? `<strong>${v.toFixed(1)}%</strong>` : `${v.toFixed(1)}%`}${dStr}</td>`;
          }).join("")}</tr>`;
        }).join("")}</tbody>
      </table>
    </div>`;
}

function renderModelAdvancedOpt() {
  const adv = DATA && DATA.advanced_opt;
  if (!adv) return;
  const tb1 = $("mopt1-tbody");
  if (tb1 && adv.mopt1_scaling) {
    const opt1 = adv.mopt1_scaling;
    const bestT1 = Math.max(...opt1.map((r) => r.top1));
    const bestAuc = Math.max(...opt1.map((r) => r.auroc || 0));
    tb1.innerHTML = opt1.map((r) => `
      <tr class="${r.top1 === bestT1 || r.auroc === bestAuc ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num">${r.top5.toFixed(1)}%</td>
        <td class="num">${r.hard_group_top1.toFixed(1)}%</td>
        <td class="num">${r.same_ms_wrong_grade}件</td>
        <td class="num"><strong>${r.auroc != null ? r.auroc.toFixed(3) : "—"}</strong></td>
      </tr>`).join("");
  }
  const tb345 = $("mopt345-tbody");
  if (tb345 && adv.mopt345_advanced) {
    tb345.innerHTML = adv.mopt345_advanced.map((r) => {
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
    }).join("");
  }
}

function renderErrorSection() {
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
  const grid = $("case-study-grid");
  if (!grid) return;
  const list = currentCaseTab === "rescued"
    ? [...DATA.kits.filter((k) => k.status === "rescued")].sort((a, b) => b.a0_rank - a.a0_rank).slice(0, 6)
    : DATA.kits.filter((k) => !k.af_hit1).slice(0, 14);
  grid.innerHTML = list.map((k) => {
    if (currentCaseTab === "rescued") {
      const wrong = k.a0_pred;
      return `
        <article class="case-card" onclick="openKitModal('${k.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div><div class="case-sub">${k.id} · ${TIER_LABELS[k.eval_tier]} · ${k.grade}</div><div class="case-title">${esc(k.name)}</div></div>
            <span class="badge rescued">救済済</span>
          </div>
          <div class="case-trio">
            <div class="case-thumb"><img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="評価" loading="lazy"><span class="case-thumb-lbl">Query</span></div>
            <div class="case-thumb"><img src="${assetUrl(`assets/catalog/${wrong.id}.jpg`)}" alt="S0誤認" loading="lazy"><span class="case-thumb-lbl ng">S0誤: ${esc(wrong.name)}</span></div>
            <div class="case-thumb"><img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="S7正解" loading="lazy"><span class="case-thumb-lbl ok">S7正解 (1位)</span></div>
          </div>
          <div class="case-note">Step 0 ${k.a0_rank}位 → Step 7 <strong>1位正解</strong>へ救済。</div>
        </article>`;
    }
    const pred = k.af_top3[0];
    const tag = k.af_same_ms_err
      ? `<span class="badge grade" style="background:var(--amber-soft);color:var(--amber)">同MS異グレード</span>`
      : `<span class="badge fail">別機体誤認</span>`;
    return `
      <article class="case-card" onclick="openKitModal('${k.id}')" style="cursor:pointer;">
        <div class="case-head">
          <div><div class="case-sub">${k.id} · ${TIER_LABELS[k.eval_tier]} · 正解 ${k.af_rank}位</div><div class="case-title">${esc(k.name)}</div></div>
          ${tag}
        </div>
        <div class="case-trio">
          <div class="case-thumb"><img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="評価" loading="lazy"><span class="case-thumb-lbl">Query</span></div>
          <div class="case-thumb"><img src="${assetUrl(`assets/catalog/${pred.id}.jpg`)}" alt="誤認" loading="lazy"><span class="case-thumb-lbl ng">1位誤: ${esc(pred.name)}</span></div>
          <div class="case-thumb"><img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="正解" loading="lazy"><span class="case-thumb-lbl ok">正解 (${k.af_rank}位)</span></div>
        </div>
        <div class="case-note">${k.af_same_ms_err ? `同機体（${esc(k.group)}）別グレードと僅差。` : "強角度・背景干渉。"}${k.af_hit3 ? " Top-3内捕捉済。" : ""}</div>
      </article>`;
  }).join("");
}

function buildMultiModelRoc(osObj, wrapId, noteId, selectId, sliderId, labelId, valId, outIds, ariaLabel) {
  const vlmModels = osObj.vlm_models || {};
  const W = 480, H = 290, padL = 46, padR = 18, padT = 18, padB = 40;
  const xOf = (v) => padL + v * (W - padL - padR);
  const yOf = (v) => H - padB - v * (H - padT - padB);

  let grid = "";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const x = xOf(v), y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#edeae3"/>`;
    grid += `<text x="${padL - 7}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
    grid += `<text x="${x}" y="${H - padB + 15}" text-anchor="middle" font-size="9.5" fill="#5b6673" font-family="IBM Plex Mono">${(v * 100).toFixed(0)}%</text>`;
  });

  const featuredKeys = [
    "gemini-4-neon-medium",
    "gemini-4-carbon-medium",
    "gemini-4-hydrogen-medium",
    "claude-opus-5-5-medium",
    "gemini-3.8-flash-tiered",
  ];
  const curves = [];
  featuredKeys.forEach((k) => {
    if (vlmModels[k]) {
      curves.push({
        label: `${MODEL_SHORT[k]} (${vlmModels[k].auroc.toFixed(3)})`,
        col: MODEL_COLORS[k] || "#1d4ed8",
        w: k === "gemini-4-neon-medium" ? 2.6 : 1.9,
        dash: "",
        roc: vlmModels[k].roc,
      });
    }
  });
  curves.push({
    label: `ベクトル単体 (${osObj.combined_conf.auroc.toFixed(3)})`,
    col: "#64748b", w: 1.8, dash: "5,3", roc: osObj.combined_conf.roc,
  });

  const paths = curves.map((c) => {
    const pts = c.roc.map((p) => `${xOf(p.fpr).toFixed(1)},${yOf(p.tpr).toFixed(1)}`).join(" ");
    return `<polyline points="${pts}" fill="none" stroke="${c.col}" stroke-width="${c.w}" ${c.dash ? `stroke-dasharray="${c.dash}"` : ""}/>`;
  }).join("");

  setHtml(wrapId, `
    <div class="legend-row" style="gap:10px;margin-bottom:10px;">
      ${curves.map((c) => `<span><i class="legend-dot" style="background:${c.col}"></i>${esc(c.label)}</span>`).join("")}
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="${esc(ariaLabel)}">
      ${grid}
      <line x1="${xOf(0)}" y1="${yOf(0)}" x2="${xOf(1)}" y2="${yOf(1)}" stroke="#cbd5e1" stroke-dasharray="4,4"/>
      ${paths}
      <text x="${(padL + W - padR) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" fill="#5b6673">未登録の誤受容率 (FPR) ／ 縦軸：登録済の正受容率 (TPR)</text>
    </svg>`);

  const carb = vlmModels["gemini-4-carbon-medium"];
  const neon = vlmModels["gemini-4-neon-medium"];
  const hyd = vlmModels["gemini-4-hydrogen-medium"];
  const vecEasy = osObj.breakdown?.easy_unk_auroc ?? osObj.combined_conf.easy_unk_auroc;
  const vecHard = osObj.breakdown?.hard_unk_auroc ?? osObj.combined_conf.hard_unk_auroc;
  setHtml(noteId, `
    <strong>分離性能の内訳（独立未知 / 近似未知）：</strong>
    ベクトル単体 <strong>${vecEasy ? vecEasy.toFixed(3) : "--"} / ${vecHard ? vecHard.toFixed(3) : "--"}</strong> →
    ${carb ? `<code>gemini-4-carbon</code> <strong>${carb.easy_unk_auroc.toFixed(3)} / ${carb.hard_unk_auroc.toFixed(3)}</strong>（${carb.direct_unk_rejected}/20）` : ""}
    ${neon ? `・<code>gemini-4-neon</code> <strong>${neon.easy_unk_auroc.toFixed(3)} / ${neon.hard_unk_auroc.toFixed(3)}</strong>（${neon.direct_unk_rejected}/20）` : ""}
    ${hyd ? `・<code>gemini-4-hydrogen</code> <strong>${hyd.easy_unk_auroc.toFixed(3)} / ${hyd.hard_unk_auroc.toFixed(3)}</strong>（${hyd.direct_unk_rejected}/20）` : ""}
  `);

  // Populate 9-model + vector select dropdown
  const sel = $(selectId);
  const slider = $(sliderId);
  if (!sel || !slider) return;

  const entries = [
    ...Object.entries(vlmModels).sort((a, b) => b[1].auroc - a[1].auroc).map(([k, v]) => ({
      key: k,
      label: `${v.display_name} (${v.api_model_id}) — AUC ${v.auroc.toFixed(3)} / 棄却 ${v.direct_unk_rejected}/20`,
      obj: v,
    })),
    {
      key: "combined_conf",
      label: `ベクトル検索単体（統合信頼度）— AUC ${osObj.combined_conf.auroc.toFixed(3)}`,
      obj: osObj.combined_conf,
    },
  ];
  const entryMap = Object.fromEntries(entries.map((e) => [e.key, e]));
  sel.innerHTML = entries.map((e) => `<option value="${esc(e.key)}">${esc(e.label)}</option>`).join("");
  if (entryMap["gemini-4-neon-medium"]) sel.value = "gemini-4-neon-medium";

  function configure() {
    const cur = entryMap[sel.value] || entries[0];
    const obj = cur.obj;
    const allS = [...obj.known_scores, ...obj.unk_scores];
    const minS = Math.floor(Math.min(...allS) * 100) / 100;
    const maxS = Math.ceil(Math.max(...allS) * 100) / 100;
    slider.min = minS.toFixed(2);
    slider.max = maxS.toFixed(2);
    slider.value = Math.min(maxS, Math.max(minS, obj.best_thr)).toFixed(2);
    setText(labelId, cur.key === "combined_conf" ? "信頼度閾値:" : "確信度閾値:");
    update();
  }

  function update() {
    const cur = entryMap[sel.value] || entries[0];
    const { known_scores: ks, unk_scores: us } = cur.obj;
    const thr = parseFloat(slider.value);
    setText(valId, thr.toFixed(2));
    const tp = ks.filter((s) => s >= thr).length;
    const fp = us.filter((s) => s >= thr).length;
    setText(outIds.tpr, `${((tp / ks.length) * 100).toFixed(1)}%`);
    setText(outIds.tnr, `${(((us.length - fp) / us.length) * 100).toFixed(1)}%`);
    setText(outIds.fp, `${fp} / ${us.length}`);
    setText(outIds.fn, `${ks.length - tp} / ${ks.length}`);
  }

  sel.addEventListener("change", configure);
  slider.addEventListener("input", update);
  configure();
}

function renderOpenSet() {
  buildMultiModelRoc(
    DATA.open_set,
    "roc-svg-wrap", "openset-breakdown-note",
    "m-sim-model-select", "thr-slider", "thr-label", "thr-val",
    { tpr: "sim-tpr", tnr: "sim-tnr", fp: "sim-fp", fn: "sim-fn" },
    "未登録製品検知ROC曲線"
  );
}

function renderModelArchTable() {
  const mRows = DATA.multimodel_vlm?.model_id_rows || [];
  const mMap = Object.fromEntries(mRows.map((r) => [r.key, r]));
  const neon = mMap["gemini-4-neon-medium"];
  const hyd = mMap["gemini-4-hydrogen-medium"];
  const f38 = mMap["gemini-3.8-flash-tiered"];
  const carb = mMap["gemini-4-carbon-medium"];
  const tbody = $("m-arch-tbody");
  if (!tbody) return;
  const items = [
    { pat: "API費 ¥0（完全自前）", model: "Step 7（SigLIP 2+1 + DINOv2パッチ + Lab）", t1: "86.0%", auc: "0.723 (テキスト融合 0.807)", cost: "¥0", use: "上位3候補選択UI・オフライン用途" },
    hyd && { pat: "高コスパ主力（推奨）", model: `Step 7 + ${hyd.display_name} (${hyd.api_model_id})`, t1: `${hyd.suit_switch.top1.toFixed(1)}% (条件 ${hyd.cond_margin.top1.toFixed(1)}%)`, auc: `${hyd.open_set.auroc.toFixed(3)} (${hyd.open_set.direct_unk_rejected}/20)`, cost: fmtYen(hyd.api_cost.cond_jpy_1k), use: "低遅延・大量トラフィック本番（2027年以降も最安水準）" },
    neon && { pat: "標準バランス（最高推奨）", model: `Step 7 + ${neon.display_name} (${neon.api_model_id})`, t1: `${neon.suit_switch.top1.toFixed(1)}% (条件 ${neon.cond_margin.top1.toFixed(1)}%)`, auc: `${neon.open_set.auroc.toFixed(3)} (${neon.open_set.direct_unk_rejected}/20)`, cost: fmtYen(neon.api_cost.cond_jpy_1k), use: "型番精度＋未登録検知の双方を最大化するリアルタイム本番" },
    f38 && { pat: "2026年末限定 最小予算", model: `Step 7 + ${f38.display_name} (${f38.api_model_id})`, t1: `${f38.cond_margin.top1.toFixed(1)}% (別機体 ${f38.suit_switch.top1.toFixed(1)}%)`, auc: `${f38.open_set.auroc.toFixed(3)} (${f38.open_set.direct_unk_rejected}/20)`, cost: `${fmtYen(f38.api_cost.cond_jpy_1k)} (1/1〜${fmtYen(f38.api_cost.cond_jpy_1k_2027)})`, use: "2026/12/31迄の半額期間向け（1/1以降はHydrogenへ切替）" },
    carb && { pat: "全指標最高精度（非同期監査）", model: `Step 7 + ${carb.display_name} (${carb.api_model_id})`, t1: `${carb.cond_margin.top1.toFixed(1)}% (単体 ${carb.always.top1.toFixed(1)}%)`, auc: `${carb.open_set.auroc.toFixed(3)} (20/20完全棄却)`, cost: fmtYen(carb.api_cost.cond_jpy_1k), use: "全9モデル最高精度・未知100%棄却（約28s/問のためバッチ・最終監査向き）" },
  ].filter(Boolean);
  tbody.innerHTML = items.map((x, idx) => `
    <tr class="${idx === 1 || idx === 2 ? "highlight-row" : ""}">
      <td><strong>${esc(x.pat)}</strong></td>
      <td>${esc(x.model)}</td>
      <td class="num"><strong>${esc(x.t1)}</strong></td>
      <td class="num">${esc(x.auc)}</td>
      <td class="num"><strong>${esc(x.cost)}</strong></td>
      <td>${esc(x.use)}</td>
    </tr>`).join("");
}

function renderExplorer() {
  const searchEl = $("exp-search"), tierEl = $("exp-tier"), gradeEl = $("exp-grade"), statusEl = $("exp-status");
  if (!searchEl || !tierEl || !gradeEl || !statusEl) return;

  function draw() {
    const q = searchEl.value.trim().toLowerCase();
    const tier = tierEl.value, grade = gradeEl.value, st = statusEl.value;
    const filtered = DATA.kits.filter((k) => {
      if (tier !== "ALL" && k.eval_tier !== tier) return false;
      if (grade !== "ALL" && k.grade !== grade) return false;
      if (st === "rescued" && k.status !== "rescued") return false;
      if (st === "still_hard" && k.af_hit1) return false;
      if (st === "both_ok" && k.status !== "both_ok") return false;
      if (q && !`${k.id} ${k.name} ${k.series} ${k.grade} ${k.group}`.toLowerCase().includes(q)) return false;
      return true;
    });
    setText("exp-count", `${filtered.length} / ${DATA.kits.length} 件`);
    setHtml("kit-grid", filtered.map((k) => {
      const bHtml = k.status === "rescued" ? `<span class="badge rescued">救済 ○</span>`
        : (!k.af_hit1 ? `<span class="badge fail">S7 ${k.af_rank}位</span>` : `<span class="badge ok">S7 ○</span>`);
      return `
        <article class="kit-card" onclick="openKitModal('${k.id}')">
          <div class="kit-card-imgs">
            <img src="${assetUrl(`assets/catalog/${k.id}.jpg`)}" alt="${esc(k.name)}" loading="lazy">
            <img src="${assetUrl(`assets/eval/${k.id}.jpg`)}" alt="${esc(k.name)}" loading="lazy">
          </div>
          <div class="kit-card-body">
            <div class="kit-badges"><span class="badge grade">${k.id} · ${k.grade}</span>${bHtml}</div>
            <div class="kit-name">${esc(k.name)}</div>
            <div class="kit-meta-row"><span>${TIER_LABELS[k.eval_tier]}</span><span>S0:${k.a0_rank}位 → S7:${k.af_rank}位</span></div>
          </div>
        </article>`;
    }).join(""));
  }
  [searchEl, tierEl, gradeEl, statusEl].forEach((el) => el.addEventListener("input", draw));
  draw();
}

window.openKitModal = function (kid) {
  const k = DATA.kits.find((x) => x.id === kid);
  if (!k) return;
  setText("modal-sub", `${k.id} · ${k.grade} · ${k.series} · ${TIER_LABELS[k.eval_tier]}`);
  setText("modal-title", k.name);
  $("modal-cat-img").src = assetUrl(`assets/catalog/${k.id}.jpg`);
  $("modal-eval-img").src = assetUrl(`assets/eval/${k.id}.jpg`);
  setText("modal-eval-cap", `評価クエリ（${TIER_LABELS[k.eval_tier]}）`);
  setHtml("modal-comparison", `
    <div style="display:flex;flex-wrap:wrap;gap:12px;padding:10px 12px;background:var(--surface-alt);border-radius:6px;">
      <span><strong>Step 0:</strong> <span class="num">${k.a0_rank}位</span></span>
      <span><strong>Step 3:</strong> <span class="num">${k.a3_rank}位</span></span>
      <span><strong>Step 6:</strong> <span class="num">${k.a6_rank}位</span></span>
      <span><strong>Step 7:</strong> <span class="num" style="color:${k.af_hit1 ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${k.af_rank}位</span></span>
    </div>`);
  setHtml("modal-cands", k.af_top3.map((c, i) => `
    <div class="cand-row ${c.id === k.id ? "is-gt" : ""}">
      <div class="num" style="font-weight:700;text-align:center;">#${i + 1}</div>
      <img src="${assetUrl(`assets/catalog/${c.id}.jpg`)}" alt="${esc(c.name)}">
      <div><div style="font-weight:700;font-size:0.86rem;">${esc(c.name)} ${c.id === k.id ? '<span class="badge ok">正解</span>' : ""}</div>
        <div class="num" style="font-size:0.74rem;color:var(--ink-muted);">${c.id} · ${c.grade}</div></div>
      <div class="num" style="text-align:right;font-weight:700;">${c.score.toFixed(3)}</div>
    </div>`).join(""));
  setHtml("modal-source-link", `出典: <a href="${esc(k.page_url)}" target="_blank" rel="noopener">${esc(k.page_url)}</a>`);
  $("kit-modal").classList.add("open");
};

function setupModal() {
  const modal = $("kit-modal");
  if (!modal) return;
  $("modal-close")?.addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.remove("open"); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") modal.classList.remove("open"); });
}

// ==========================================================================
// 4. TAB 3: FINE-GRAINED PARTS IDENTIFICATION (分解部品表 80部品)
// ==========================================================================
function renderPartsReport() {
  const pb = DATA && DATA.parts_benchmark;
  if (!pb) return;
  renderPartsSummary(pb);
  renderPartsFormats(pb);
  renderPartsBackbones(pb);
  renderPartsAblation(pb);
  renderPartsAdvancedOpt(pb);
  renderPartsVlm(pb);
  renderPartsErrors(pb);
  renderPartsOpenSet(pb);
  renderPartsArchTable(pb);
  renderPartsExplorer(pb);
}

function renderPartsSummary(pb) {
  const base = pb.ablation_runner[0];
  const vecBest = pb.ablation_runner[pb.ablation_runner.length - 1];
  const pRows = DATA.multimodel_vlm?.parts_id_rows || [];
  const bestVlm = pRows.length ? pRows.reduce((a, b) => (b.cond_margin.top1 > a.cond_margin.top1 ? b : a), pRows[0]) : null;
  const bestAuc = pRows.length ? pRows.reduce((a, b) => (b.open_set.auroc > a.open_set.auroc ? b : a), pRows[0]) : null;
  const aucVec = pb.open_set.combined_conf.auroc;

  setText("pkpi-base-t1", `${base.top1.toFixed(1)}%`);
  setText("pkpi-base-sub", `横断 Top-5 ${base.top5.toFixed(1)}% ／ 製品内 ${base.within_kit_top1.toFixed(1)}%`);

  setHtml("pkpi-vec-t1", `${vecBest.top1.toFixed(1)}% <span class="delta-badge">+${(vecBest.top1 - base.top1).toFixed(1)} pt</span>`);
  setText("pkpi-vec-sub", `Top-3 ${vecBest.top3.toFixed(1)}% ／ Top-5 ${vecBest.top5.toFixed(1)}% ／ 製品内 ${vecBest.within_kit_top1.toFixed(1)}%`);

  if (bestVlm) {
    setHtml("pkpi-vlm-t1", `${bestVlm.cond_margin.top1.toFixed(1)}% <span class="delta-badge">+${(bestVlm.cond_margin.top1 - base.top1).toFixed(1)} pt</span>`);
    setText("pkpi-vlm-sub", `${bestVlm.display_name} (${bestVlm.api_model_id}) ／ 候補内正答率 ${bestVlm.always.in_cand_acc.toFixed(1)}%`);
  }
  if (bestAuc) {
    setText("pkpi-auc", bestAuc.open_set.auroc.toFixed(3));
    setText("pkpi-auc-sub", `ベクトル単体 ${aucVec.toFixed(3)} → ${bestAuc.display_name}（未登録 ${bestAuc.open_set.direct_unk_rejected}/20 完全棄却）`);
  }

  const p1 = pb.ablation_runner[1], p2 = pb.ablation_runner[2];
  const dg4 = pb.backbone_runner.find((b) => b.key === "dinov2b_rot4");
  const dp4 = pb.backbone_runner.find((b) => b.key === "dinov2b_patch_rot4");
  const fmtRun = pb.catalog_formats.find((f) => f.key === "runner_p5");
  const fmtMan = pb.catalog_formats.find((f) => f.key === "manual_p5");
  const pMap = Object.fromEntries(pRows.map((r) => [r.key, r]));
  const neon = pMap["gemini-4-neon-medium"], carb = pMap["gemini-4-carbon-medium"], hyd = pMap["gemini-4-hydrogen-medium"];

  if (p1 && p2) setHtml("ptk-1", `0°単一登録（<strong>${p1.top1.toFixed(1)}%</strong>）から 4方向回転インデックス（P-Step 2）のみで <strong>${p2.top1.toFixed(1)}%（+${(p2.top1 - p1.top1).toFixed(1)}pt）</strong> へ大幅向上。`);
  if (dg4 && dp4) setHtml("ptk-2", `DINOv2 単体は完成品 22% → 部品 <strong>${dg4.top1.toFixed(1)}%</strong>（パッチMaxSim <strong>${dp4.top1.toFixed(1)}%</strong>）。P-Opt 4 大型パッチ換装で Top-5 <strong>97.5%</strong>。`);
  if (fmtRun && fmtMan) setHtml("ptk-3", `実写ランナー（<strong>${fmtRun.top1.toFixed(1)}%</strong>・Top-5 ${fmtRun.top5.toFixed(1)}%）がモノクロ説明書線画（<strong>${fmtMan.top1.toFixed(1)}%</strong>）を +${(fmtRun.top1 - fmtMan.top1).toFixed(1)}pt 上回る。`);
  if (neon && carb && hyd) setHtml("ptk-4", `2.5 / 3.0 / 3.5-Lite は劣化。<strong>4 Hydrogen (${hyd.cond_margin.top1.toFixed(1)}%)</strong>・<strong>4 Neon (${neon.cond_margin.top1.toFixed(1)}%・AUC ${neon.open_set.auroc.toFixed(3)}・20/20棄却)</strong>・<strong>4 Carbon (${carb.cond_margin.top1.toFixed(1)}%・20/20棄却)</strong> が圧勝。`);
  setHtml("ptk-5", `型番識別（Tab 2）で製品を確定し20部品へ絞り込むと、ベクトル単体のみで <strong>製品内 Top-1 ${vecBest.within_kit_top1.toFixed(1)}% / Top-3 ${vecBest.within_kit_top3.toFixed(1)}%</strong>。`);
}

function renderPartsFormats(pb) {
  const rows = pb.catalog_formats;
  const bestT1 = Math.max(...rows.map((r) => r.top1));
  setHtml("p-formats-tbody", rows.map((r) => {
    const c = r.categories;
    return `
      <tr class="${r.top1 === bestT1 ? "highlight-row" : ""}">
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
  }).join(""));
}

function renderPartsBackbones(pb) {
  const rows = [...pb.backbone_runner].sort((a, b) => b.top1 - a.top1);
  setHtml("p-backbone-bars", rows.map((r) => `
    <div class="bar-row">
      <div class="bar-label" title="${esc(r.method)}">${esc(r.method)}<small>${esc(r.family)} · 製品内 ${r.within_kit_top1.toFixed(1)}%</small></div>
      <div class="bar-track">
        <div class="bar-fill-top5" style="width:${r.top5}%"></div>
        <div class="bar-fill-top1 ${FAMILY_BAR_CLASS[r.family] || ""}" style="width:${r.top1}%"></div>
      </div>
      <div class="bar-val">${r.top1.toFixed(1)}% <span>/ ${r.top5.toFixed(0)}%</span></div>
    </div>`).join(""));

  const s2_0 = pb.backbone_runner.find((b) => b.key === "siglip2_raw_0");
  const s2_4 = pb.backbone_runner.find((b) => b.key === "siglip2_rot4");
  const s1_0 = pb.backbone_runner.find((b) => b.key === "siglip1_raw_0");
  const s1_4 = pb.backbone_runner.find((b) => b.key === "siglip1_rot4");
  const d_0 = pb.backbone_runner.find((b) => b.key === "dinov2b_raw_0");
  const d_4 = pb.backbone_runner.find((b) => b.key === "dinov2b_rot4");
  if (s2_0 && s2_4 && s1_0 && s1_4 && d_0 && d_4) {
    setHtml("p-backbone-insight",
      `<strong>4方向回転の効果：</strong>SigLIP 2 <strong>${s2_0.top1}%→${s2_4.top1}%</strong> ／ SigLIP 1 <strong>${s1_0.top1}%→${s1_4.top1}%</strong> ／ DINOv2 <strong>${d_0.top1}%→${d_4.top1}%</strong>。全系統で回転不変性が大幅寄与。`);
  }
}

function renderPartsAblation(pb) {
  const steps = pb.ablation_runner;
  const W = 940, H = 280, padL = 50, padR = 24, padT = 24, padB = 58;
  const n = steps.length, colW = (W - padL - padR) / n;
  const yOf = (v) => H - padB - (v / 100) * (H - padT - padB);

  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((v) => {
    const y = yOf(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2dfd7" stroke-dasharray="3,3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5b6673" font-family="IBM Plex Mono">${v}%</text>`;
  });
  const t3Pts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.top3).toFixed(1)}`).join(" ");
  const wkPts = steps.map((s, i) => `${(padL + i * colW + colW / 2).toFixed(1)},${yOf(s.within_kit_top1).toFixed(1)}`).join(" ");

  const bars = steps.map((s, i) => {
    const cx = padL + i * colW + colW / 2, bw = Math.min(60, colW * 0.48);
    const y1 = yOf(s.top1), h1 = H - padB - y1;
    const fill = i === n - 1 ? "#0f766e" : i === 0 ? "#64748b" : "#1d4ed8";
    const delta = i > 0 ? s.top1 - steps[i - 1].top1 : 0;
    const dTxt = i === 0 ? "基準" : `${delta >= 0 ? "+" : ""}${delta.toFixed(1)}`;
    const [l1, l2] = (s.short_label || `${s.step}\n`).split("\n");
    return `<g>
      <rect x="${(cx - bw / 2).toFixed(1)}" y="${y1.toFixed(1)}" width="${bw.toFixed(1)}" height="${h1.toFixed(1)}" rx="3" fill="${fill}" opacity="${i === n - 1 ? 1 : 0.88}"/>
      <text x="${cx.toFixed(1)}" y="${(y1 - 6).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${s.top1.toFixed(1)}%</text>
      <text x="${cx.toFixed(1)}" y="${(y1 + 16).toFixed(1)}" text-anchor="middle" font-size="9.2" font-weight="600" fill="#fff" font-family="IBM Plex Mono">${dTxt}</text>
      <text x="${cx.toFixed(1)}" y="${H - padB + 17}" text-anchor="middle" font-size="10" font-weight="700" fill="#14171a" font-family="IBM Plex Mono">${esc(l1)}</text>
      <text x="${cx.toFixed(1)}" y="${H - padB + 33}" text-anchor="middle" font-size="10" fill="#5b6673">${esc(l2 || "")}</text>
    </g>`;
  }).join("");

  setHtml("p-ablation-chart-wrap", `
    <div class="legend-row">
      <span><i class="legend-dot" style="background:#1d4ed8"></i>棒：横断80部品 Top-1</span>
      <span><i class="legend-dot" style="background:#0f766e"></i>破線：横断 Top-3</span>
      <span><i class="legend-dot" style="background:#b45309"></i>点線：製品内20部品 Top-1</span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="部品識別6段階アブレーション">
      ${grid}${bars}
      <polyline points="${t3Pts}" fill="none" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,3"/>
      <polyline points="${wkPts}" fill="none" stroke="#b45309" stroke-width="1.8" stroke-dasharray="2,3"/>
    </svg>`);

  setHtml("p-ablation-tbody", steps.map((s, i) => `
    <tr class="${i === n - 1 ? "highlight-row" : ""}">
      <td class="num" style="white-space:nowrap;"><strong>${esc(s.step)}</strong></td>
      <td><strong>${esc(s.method)}</strong><div class="price-sub">${esc(s.desc)}</div></td>
      <td class="num"><strong>${s.top1.toFixed(1)}%</strong></td>
      <td class="num">${i === 0 ? "—" : fmtDelta(s.top1 - steps[i - 1].top1, 1)}</td>
      <td class="num">${s.top3.toFixed(1)}%</td>
      <td class="num">${s.top5.toFixed(1)}%</td>
      <td class="num"><strong>${s.within_kit_top1.toFixed(1)}%</strong></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T1"].top1)}">${s.tiers["P-T1"].top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T2"].top1)}">${s.tiers["P-T2"].top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(s.tiers["P-T3"].top1)}">${s.tiers["P-T3"].top1.toFixed(0)}%</span></td>
    </tr>`).join(""));

  const ft = pb.full_tier_runner;
  setHtml("p-full-tier-wrap", `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead><tr><th>環境ティア（全80部品×3）</th><th class="num">横断T1</th><th class="num">横断T5</th><th class="num">製品内T1</th></tr></thead>
        <tbody>${["P-T1", "P-T2", "P-T3"].map((k) => `
          <tr>
            <td><strong>${PART_TIER_LABELS[k]}</strong></td>
            <td class="num"><span class="heat-cell" style="${heatStyle(ft[k].top1)}">${ft[k].top1.toFixed(1)}%</span></td>
            <td class="num">${ft[k].top5.toFixed(1)}%</td>
            <td class="num"><strong>${ft[k].within_kit_top1.toFixed(1)}%</strong></td>
          </tr>`).join("")}
        </tbody>
      </table>
    </div>`);

  const last = steps[steps.length - 1];
  setHtml("p-category-wrap", `
    <div class="table-wrap" style="margin-bottom:0;">
      <table>
        <thead><tr><th>部品カテゴリ（各20部品）</th><th class="num">横断T1</th><th class="num">横断T3</th><th class="num">横断T5</th></tr></thead>
        <tbody>${["armor_color", "armor_white", "frame_gray", "weapon_equip"].map((ck) => {
          const d = last.categories[ck];
          return `<tr><td><strong>${PART_CAT_LABELS[ck]}</strong></td>
            <td class="num"><span class="heat-cell" style="${heatStyle(d.top1)}">${d.top1.toFixed(1)}%</span></td>
            <td class="num">${d.top3.toFixed(1)}%</td><td class="num">${d.top5.toFixed(1)}%</td></tr>`;
        }).join("")}</tbody>
      </table>
    </div>`);
}

function renderPartsAdvancedOpt(pb) {
  const adv = pb.advanced_opt;
  if (!adv) return;
  const tb4 = $("popt4-tbody");
  if (tb4 && adv.popt4_large_backbones) {
    tb4.innerHTML = adv.popt4_large_backbones.map((r) => `
      <tr class="${r.key === "p5_with_dreg_patch" || r.key === "p_ultra_vec" ? "highlight-row" : ""}" style="${r.key === "siglip2_large_rot4" ? "background:#fff7f7;" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num"><strong>${r.top5.toFixed(1)}%</strong></td>
        <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
        <td class="num">${r.categories.frame_gray.toFixed(0)}%</td>
        <td class="num"><strong>${r.auroc != null ? r.auroc.toFixed(3) : "—"}</strong></td>
      </tr>`).join("");
  }
  const tb3 = $("popt3-tbody");
  if (tb3 && adv.popt3_clahe) {
    tb3.innerHTML = adv.popt3_clahe.map((r) => `
      <tr class="${r.key === "p5_dreg_plus_clahe" || r.key === "s2_natural_plus_clahe" ? "highlight-row" : ""}">
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num"><strong>${r.top1.toFixed(1)}%</strong></td>
        <td class="num">${r.top3.toFixed(1)}%</td>
        <td class="num"><strong>${r.top5.toFixed(1)}%</strong></td>
        <td class="num">${r.within_kit_top1.toFixed(1)}%</td>
        <td class="num">${r.categories.armor_white.toFixed(0)}%</td>
        <td class="num"><strong>${r.categories.frame_gray.toFixed(0)}%</strong></td>
      </tr>`).join("");
  }
}

function renderPartsVlm(pb) {
  const mm = DATA && DATA.multimodel_vlm;
  if (!mm || !mm.parts_id_rows) return;
  const rows = mm.parts_id_rows;
  const p5 = pb.ablation_runner[pb.ablation_runner.length - 1];

  const baseTr = `
    <tr style="background:var(--surface-alt);">
      <td>${vendorPill("vec")} <strong>P-Step 5 ベクトル単体（候補元）</strong><div class="price-sub">Top-3 90.0%（VLM候補上限 90.0%）</div></td>
      <td class="num"><strong>${p5.top1.toFixed(1)}%</strong></td>
      <td class="num">—</td>
      <td class="num">88.9%</td>
      <td class="num"><span class="heat-cell" style="${heatStyle(p5.tiers["P-T1"].top1)}">${p5.tiers["P-T1"].top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(p5.tiers["P-T2"].top1)}">${p5.tiers["P-T2"].top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(p5.tiers["P-T3"].top1)}">${p5.tiers["P-T3"].top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(p5.categories.armor_white.top1)}">${p5.categories.armor_white.top1.toFixed(0)}%</span></td>
      <td class="num"><span class="heat-cell" style="${heatStyle(p5.categories.frame_gray.top1)}">${p5.categories.frame_gray.top1.toFixed(0)}%</span></td>
      <td class="num">0.855<div class="price-sub">ベクトル</div></td>
      <td class="num">0.6s</td>
      <td class="num"><strong>¥0</strong></td>
    </tr>`;

  const vlmTrs = rows.map((r) => {
    const t = r.cond_margin.tiers, c = r.cond_margin.cats;
    const isHi = r.key === "gemini-4-neon-medium" || r.key === "gemini-4-carbon-medium" || r.key === "gemini-4-hydrogen-medium";
    const isBad = r.always.top1 < 75;
    const c27 = r.api_cost.cond_jpy_1k_2027 ? `<div class="price-sub" style="color:var(--amber);">2027/1〜 ${fmtYen(r.api_cost.cond_jpy_1k_2027)}</div>` : "";
    return `
      <tr class="${isHi ? "highlight-row" : ""}" style="${isBad ? "background:#fff8f8;" : ""}">
        <td>${modelCellHtml(r)}</td>
        <td class="num"><span class="heat-cell" style="${heatStyle(r.always.top1)}">${r.always.top1.toFixed(1)}%</span></td>
        <td class="num"><strong>${r.cond_margin.top1.toFixed(1)}%</strong><div class="price-sub">+${r.cond_margin.fixes}/-${r.cond_margin.breaks}</div></td>
        <td class="num"><strong>${r.always.in_cand_acc.toFixed(1)}%</strong></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T1"])}">${t["P-T1"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T2"])}">${t["P-T2"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(t["P-T3"])}">${t["P-T3"].toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.armor_white)}">${c.armor_white.toFixed(0)}%</span></td>
        <td class="num"><span class="heat-cell" style="${heatStyle(c.frame_gray)}">${c.frame_gray.toFixed(0)}%</span></td>
        <td class="num"><strong>${r.open_set.auroc.toFixed(3)}</strong><div class="price-sub">${r.open_set.direct_unk_rejected}/20 棄却</div></td>
        <td class="num">${fmtSec(r.measured_sec_per_query)}</td>
        <td class="num"><strong>${fmtYen(r.api_cost.cond_jpy_1k)}</strong> / ${fmtYen(r.api_cost.always_jpy_1k)}${c27}</td>
      </tr>`;
  }).join("");
  setHtml("p-vlm-tbody", baseTr + vlmTrs);

  const svgWrap = $("p-vlm-cost-svg-wrap");
  if (svgWrap) {
    svgWrap.innerHTML = buildCostParetoSVG(rows, {
      W: 540, H: 280, yMin: 74, yMax: 92,
      baseVal: 80.0, baseLabel: "P-Step 5 = 80.0%",
      ceilingVal: 90.0, ceilingLabel: "候補上限 = 90.0%",
      getY: (r) => r.cond_margin.top1,
      getY2: null,
      getCost: (r) => r.api_cost.cond_jpy_1k,
      ariaLabel: "部品識別 9モデル精度対API費用",
    });
  }

  const pMap = Object.fromEntries(rows.map((r) => [r.key, r]));
  const carb = pMap["gemini-4-carbon-medium"], neon = pMap["gemini-4-neon-medium"], hyd = pMap["gemini-4-hydrogen-medium"], f38 = pMap["gemini-3.8-flash-tiered"];
  setHtml("p-vlm-verdict", `
    <strong>部品識別 9モデル再計測の要点：</strong>
    <ul class="compact-bullets" style="margin-top:4px;">
      <li><strong>精度上限に肉薄</strong>：候補内に正解がある72部品に対し、<code>gemini-4-carbon</code> は <strong>${carb ? carb.always.in_cand_acc.toFixed(1) : "--"}%（70/72正解・全体 ${carb ? carb.cond_margin.top1.toFixed(1) : "--"}%）</strong>、<code>gemini-4-neon</code> は <strong>${neon ? neon.always.in_cand_acc.toFixed(1) : "--"}%（全体 ${neon ? neon.cond_margin.top1.toFixed(1) : "--"}%）</strong>。</li>
      <li><strong>未登録20部品の完全棄却</strong>：<code>gemini-4-neon</code>（AUC <strong>${neon ? neon.open_set.auroc.toFixed(3) : "--"}</strong>）と <code>gemini-4-carbon</code>（AUC <strong>${carb ? carb.open_set.auroc.toFixed(3) : "--"}</strong>）は <strong>20/20（100%）直接棄却</strong>。</li>
      <li><strong>実運用スイートスポット</strong>：<code>gemini-4-hydrogen</code>（${hyd ? hyd.cond_margin.top1.toFixed(1) : "--"}%・AUC ${hyd ? hyd.open_set.auroc.toFixed(3) : "--"}・${hyd ? fmtYen(hyd.api_cost.cond_jpy_1k) : "--"}/1k・${hyd ? fmtSec(hyd.measured_sec_per_query) : "--"}）または <code>gemini-3.8-flash</code>（${f38 ? f38.cond_margin.top1.toFixed(1) : "--"}%・年末迄 ${f38 ? fmtYen(f38.api_cost.cond_jpy_1k) : "--"}/1k）。</li>
    </ul>`);
}

function renderPartsErrors(pb) {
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
  const grid = $("p-case-study-grid");
  if (!grid) return;
  const list = currentPartCaseTab === "rescued"
    ? [...pb.parts.filter((p) => p.status === "rescued")].sort((a, b) => b.p0_rank - a.p0_rank).slice(0, 6)
    : pb.parts.filter((p) => !p.p5_hit1).slice(0, 12);

  grid.innerHTML = list.map((p) => {
    if (currentPartCaseTab === "rescued") {
      const w = p.p0_pred;
      return `
        <article class="case-card" onclick="openPartModal('${p.id}')" style="cursor:pointer;">
          <div class="case-head">
            <div><div class="case-sub">${p.id} · ${esc(partKitShort(p))} · ${esc(p.part_code)}</div><div class="case-title">${esc(p.name_jp)}</div></div>
            <span class="badge rescued">救済済</span>
          </div>
          <div class="case-trio">
            <div class="case-thumb"><img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="Query" loading="lazy"><span class="case-thumb-lbl">${p.primary_tier}</span></div>
            <div class="case-thumb"><img src="${assetUrl(`assets/parts/runner/${w.id}.jpg`)}" alt="P0誤" loading="lazy"><span class="case-thumb-lbl ng">P0誤: ${esc(w.part_code)}</span></div>
            <div class="case-thumb"><img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="P5正" loading="lazy"><span class="case-thumb-lbl ok">P5正: ${esc(p.part_code)}</span></div>
          </div>
          <div class="case-note">P-Step 0 ${p.p0_rank}位 → 4方向回転＋パッチリランクで <strong>1位正解</strong>へ救済。</div>
        </article>`;
    }
    const pred = p.p5_top3[0];
    const tag = p.p5_same_kit_err
      ? `<span class="badge grade" style="background:var(--amber-soft);color:var(--amber)">同一製品内誤認</span>`
      : `<span class="badge fail">別製品誤認</span>`;
    return `
      <article class="case-card" onclick="openPartModal('${p.id}')" style="cursor:pointer;">
        <div class="case-head">
          <div><div class="case-sub">${p.id} · ${esc(partKitShort(p))} · 横断 ${p.p5_rank}位 / 製品内 ${p.p5_within_rank}位</div><div class="case-title">${esc(p.part_code)} ${esc(p.name_jp)}</div></div>
          ${tag}
        </div>
        <div class="case-trio">
          <div class="case-thumb"><img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="Query" loading="lazy"><span class="case-thumb-lbl">${p.primary_tier}</span></div>
          <div class="case-thumb"><img src="${assetUrl(`assets/parts/runner/${pred.id}.jpg`)}" alt="誤" loading="lazy"><span class="case-thumb-lbl ng">1位誤: ${esc(pred.part_code)}</span></div>
          <div class="case-thumb"><img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="正" loading="lazy"><span class="case-thumb-lbl ok">正解 (${p.p5_rank}位)</span></div>
        </div>
        <div class="case-note">${p.p5_same_kit_err ? "同一製品内の類似形状部品と僅差。" : "別製品の同系色部品と接近。"}${p.p5_hit5 ? " Top-5捕捉済（Gemini 4で救済対象）。" : " Top-5外。"}</div>
      </article>`;
  }).join("");
}

function renderPartsOpenSet(pb) {
  buildMultiModelRoc(
    pb.open_set,
    "p-roc-svg-wrap", "p-openset-note",
    "p-sim-model-select", "p-thr-slider", "p-thr-label", "p-thr-val",
    { tpr: "psim-tpr", tnr: "psim-tnr", fp: "psim-fp", fn: "psim-fn" },
    "未登録部品検知ROC曲線"
  );

  const unkSorted = [...pb.unknowns].sort((a, b) => b.top1_score - a.top1_score);
  setHtml("p-unknown-tbody", unkSorted.map((u) => {
    const diffBadge = u.difficulty === "HARD_UNK"
      ? `<span class="badge grade" style="background:var(--vermilion-soft);color:var(--vermilion)">高難度近似</span>`
      : `<span class="badge grade">独立機体</span>`;
    return `
      <tr>
        <td class="num">${esc(u.id)}</td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;">
            <img src="${assetUrl(`assets/parts/unknown/${u.id}.jpg`)}" alt="${esc(u.name_jp)}" style="width:36px;height:36px;object-fit:contain;background:#f4f3ef;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <div><strong>${esc(u.name_jp)}</strong><div class="price-sub">${esc(u.kit_name)}（${u.primary_tier}）</div></div>
          </div>
        </td>
        <td>${diffBadge}</td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;">
            <img src="${assetUrl(`assets/parts/runner/${u.closest_part_id}.jpg`)}" alt="${esc(u.closest_part_name)}" style="width:34px;height:34px;object-fit:contain;background:#f4f3ef;border-radius:3px;border:1px solid var(--border);flex-shrink:0;" loading="lazy">
            <div><strong>${esc(u.closest_part_code)}</strong> ${esc(u.closest_part_name)}<div class="price-sub">${esc(u.closest_kit_name)}</div></div>
          </div>
        </td>
        <td class="num"><strong>${u.top1_score.toFixed(3)}</strong></td>
        <td class="num">${u.margin.toFixed(3)}</td>
      </tr>`;
  }).join(""));
}

function renderPartsArchTable(pb) {
  const pRows = DATA.multimodel_vlm?.parts_id_rows || [];
  const pMap = Object.fromEntries(pRows.map((r) => [r.key, r]));
  const hyd = pMap["gemini-4-hydrogen-medium"], neon = pMap["gemini-4-neon-medium"], carb = pMap["gemini-4-carbon-medium"];
  const tbody = $("p-arch-tbody");
  if (!tbody) return;
  const items = [
    { pat: "API費 ¥0（型番既知前提）", model: "P-Step 5 + DINOv2-reg4 パッチ（P-Opt 4）", t1: "横断 81.2% / 製品内 86.2%", auc: "0.855 (融合 0.871)", cost: "¥0" },
    hyd && { pat: "高コスパ主力（推奨）", model: `P-Step 5 + ${hyd.display_name} (${hyd.api_model_id})`, t1: `${hyd.cond_margin.top1.toFixed(1)}% (候補内 ${hyd.always.in_cand_acc.toFixed(1)}%)`, auc: `${hyd.open_set.auroc.toFixed(3)} (${hyd.open_set.direct_unk_rejected}/20)`, cost: fmtYen(hyd.api_cost.cond_jpy_1k) },
    neon && { pat: "標準バランス（最高推奨）", model: `P-Step 5 + ${neon.display_name} (${neon.api_model_id})`, t1: `${neon.cond_margin.top1.toFixed(1)}% (候補内 ${neon.always.in_cand_acc.toFixed(1)}%)`, auc: `${neon.open_set.auroc.toFixed(3)} (20/20完全棄却)`, cost: fmtYen(neon.api_cost.cond_jpy_1k) },
    carb && { pat: "部品最高精度枠（非同期バッチ）", model: `P-Step 5 + ${carb.display_name} (${carb.api_model_id})`, t1: `${carb.cond_margin.top1.toFixed(1)}% (候補内 ${carb.always.in_cand_acc.toFixed(1)}%)`, auc: `${carb.open_set.auroc.toFixed(3)} (20/20完全棄却)`, cost: fmtYen(carb.api_cost.cond_jpy_1k) },
  ].filter(Boolean);
  tbody.innerHTML = items.map((x, idx) => `
    <tr class="${idx === 1 || idx === 2 ? "highlight-row" : ""}">
      <td><strong>${esc(x.pat)}</strong></td>
      <td>${esc(x.model)}</td>
      <td class="num"><strong>${esc(x.t1)}</strong></td>
      <td class="num">${esc(x.auc)}</td>
      <td class="num"><strong>${esc(x.cost)}</strong></td>
    </tr>`).join("");
}

function renderPartsExplorer(pb) {
  const searchEl = $("pexp-search"), kitEl = $("pexp-kit"), tierEl = $("pexp-tier"), catEl = $("pexp-cat"), statusEl = $("pexp-status");
  if (!searchEl || !kitEl || !tierEl || !catEl || !statusEl) return;

  function draw() {
    const q = searchEl.value.trim().toLowerCase();
    const kit = kitEl.value, tier = tierEl.value, cat = catEl.value, st = statusEl.value;
    const filtered = pb.parts.filter((p) => {
      if (kit !== "ALL" && p.slug !== kit) return false;
      if (tier !== "ALL" && p.primary_tier !== tier) return false;
      if (cat !== "ALL" && p.category !== cat) return false;
      if (st === "rescued" && p.status !== "rescued") return false;
      if (st === "still_hard" && p.p5_hit1) return false;
      if (st === "both_ok" && p.status !== "both_ok") return false;
      if (q && !`${p.id} ${p.part_code} ${p.name_jp} ${p.kit_name} ${p.kit_short} ${p.category}`.toLowerCase().includes(q)) return false;
      return true;
    });
    setText("pexp-count", `${filtered.length} / ${pb.parts.length} 件`);
    setHtml("part-grid", filtered.map((p) => {
      const bHtml = p.status === "rescued" ? `<span class="badge rescued">救済 ○</span>`
        : (!p.p5_hit1 ? `<span class="badge fail">P5 ${p.p5_rank}位</span>` : `<span class="badge ok">P5 ○</span>`);
      return `
        <article class="kit-card" onclick="openPartModal('${p.id}')">
          <div class="part-card-trio">
            <img src="${assetUrl(`assets/parts/manual/${p.id}.jpg`)}" alt="${esc(p.part_code)} 線画" loading="lazy">
            <img src="${assetUrl(`assets/parts/runner/${p.id}.jpg`)}" alt="${esc(p.part_code)} ランナー" loading="lazy">
            <img src="${assetUrl(`assets/parts/query/${p.id}.jpg`)}" alt="${esc(p.part_code)} 単体" loading="lazy">
          </div>
          <div class="kit-card-body">
            <div class="kit-badges"><span class="badge grade">${esc(p.id)} · ${esc(p.part_code)}</span>${bHtml}</div>
            <div class="kit-name">${esc(p.name_jp)}</div>
            <div class="kit-meta-row"><span>${esc(partKitShort(p))} · ${p.primary_tier}</span><span>P0:${p.p0_rank}位 → P5:${p.p5_rank}位</span></div>
          </div>
        </article>`;
    }).join(""));
  }
  [searchEl, kitEl, tierEl, catEl, statusEl].forEach((el) => el.addEventListener("input", draw));
  draw();
}

window.openPartModal = function (pid) {
  const pb = DATA && DATA.parts_benchmark;
  if (!pb) return;
  const p = pb.parts.find((x) => x.id === pid);
  if (!p) return;
  setText("pmodal-sub", `${p.id} · ${p.part_code} · ${p.kit_name} · ${PART_CAT_LABELS[p.category]} · ${PART_TIER_LABELS[p.primary_tier]}`);
  setText("pmodal-title", `${p.part_code}：${p.name_jp}`);
  $("pmodal-manual-img").src = assetUrl(`assets/parts/manual/${p.id}.jpg`);
  $("pmodal-runner-img").src = assetUrl(`assets/parts/runner/${p.id}.jpg`);
  $("pmodal-query-img").src = assetUrl(`assets/parts/query/${p.id}.jpg`);
  setText("pmodal-query-cap", `評価単体部品（${PART_TIER_LABELS[p.primary_tier]}）`);
  setHtml("pmodal-comparison", `
    <div style="display:flex;flex-wrap:wrap;gap:12px;padding:10px 12px;background:var(--surface-alt);border-radius:6px;">
      <span><strong>P-Step 0:</strong> <span class="num">${p.p0_rank}位</span></span>
      <span><strong>P-Step 5 (横断80):</strong> <span class="num" style="color:${p.p5_hit1 ? "var(--emerald)" : "var(--vermilion)"};font-weight:700;">${p.p5_rank}位</span></span>
      <span><strong>製品内20:</strong> <span class="num">${p.p5_within_rank}位</span></span>
      <span><strong>説明書線画:</strong> <span class="num">${p.manual_rank}位</span></span>
    </div>`);
  setHtml("pmodal-cands", p.p5_top3.map((c, i) => `
    <div class="cand-row ${c.id === p.id ? "is-gt" : ""}">
      <div class="num" style="font-weight:700;text-align:center;">#${i + 1}</div>
      <img src="${assetUrl(`assets/parts/runner/${c.id}.jpg`)}" alt="${esc(c.name_jp)}" style="object-fit:contain;background:#f4f3ef;">
      <div><div style="font-weight:700;font-size:0.86rem;">${esc(c.part_code)} ${esc(c.name_jp)} ${c.id === p.id ? '<span class="badge ok">正解</span>' : ""}</div>
        <div class="num" style="font-size:0.74rem;color:var(--ink-muted);">${c.id} · ${esc(c.kit_name)}</div></div>
      <div class="num" style="text-align:right;font-weight:700;">${c.score.toFixed(3)}</div>
    </div>`).join(""));
  $("part-modal").classList.add("open");
};

function setupPartModal() {
  const modal = $("part-modal");
  if (!modal) return;
  $("pmodal-close")?.addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.remove("open"); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") modal.classList.remove("open"); });
}

// ==========================================================================
// 5. Init
// ==========================================================================
async function init() {
  setupNavigation();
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
    renderOverview();
    renderAdaptiveHybrid();
    renderSummaryKPIs();
    renderBackbones();
    renderAblation();
    renderVlmBenchmark();
    renderClaudeRerank();
    renderContourBgStudy();
    renderModelAdvancedOpt();
    renderErrorSection();
    renderOpenSet();
    renderModelArchTable();
    renderExplorer();
    renderPartsReport();
    updateScrollProgress();
  } catch (err) {
    console.error("Failed to load benchmark_data.json:", err);
    setHtml("ov-kpi-strip", `<div class="callout warn" style="grid-column:1/-1;">データ読込に失敗しました: ${esc(err.message)}</div>`);
  }
}

init();
