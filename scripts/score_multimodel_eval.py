#!/usr/bin/env python3
"""
Auditable Multi-Model VLM Benchmark Scorer & Official Dec-2026 API Cost Estimator.

Scores all model-pinned Swarm blind evaluations (executed via plan quota) for:
  - Suite A (Model-ID): 120 blind 3-view sheets (100 known + 20 unknown)
  - Suite B (Parts-ID): 100 blind full-res runner sheets (80 known + 20 unknown)

Computes exact:
  - Always-On Top-1 (overall, per-tier T1-T4 / P-T1-P-T3, hard-group 57 / unique 43, same-MS wrong grade)
  - Conditional Low-Margin 2-Stage Top-1 (Step 7 / P-Step 5 + VLM only on low-margin queries)
  - Suit-Switch Hybrid Top-1 (Model-ID cross-MS override rule, directly comparable with Claude 5.5 13-config suite)
  - High-Confidence Hybrid Top-1 & Calibration Accuracy
  - Open-Set Unknown Detection AUROC (Overall / Hard-Unknown / Easy-Unknown), ROC curve, Direct Unknown Rejection (/20)
  - Exact McNemar two-sided p-value vs embedding baseline (Step 7 = 86.0%, P-Step 5 = 80.0%)
  - Official Dec-2026 API-call cost estimates per 1,000 queries (USD & JPY @ 150 JPY/USD)
    for Always-On, Conditional Low-Margin, and Low-Thinking / Optimized modes.

Zero external pip dependencies (Python 3.12 stdlib only).
"""
import json
import math
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/PG-Darksan/gunpla-recognition-benchmark")
BENCH_JSON = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
RAW_SAVE_DIR = REPO_ROOT / "experiments" / "multimodel_vlm"

SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f6c59c44-1030-432c-9cff-f6a74007f576/scratch")
RES_DIR = SCRATCH / "multimodel_eval" / "results"
KEY_DIR = SCRATCH / "secret_keys"

USD_TO_JPY = 150.0

# Verified official API list prices as of 2026-12-06 (USD per 1M tokens)
# Sources: Google AI Studio Pricing (aistudio.google.com/docs/pricing) & Anthropic Platform Pricing
MODEL_REGISTRY = {
    "gemini-2.5-flash": {
        "display_name": "Gemini 2.5 Flash",
        "api_model_id": "gemini-2.5-flash",
        "swarm_model_id": "gemini-2.5-flash",
        "vendor": "Google",
        "family": "Gemini 2.5",
        "effort": "default",
        "in_usd": 0.30,
        "out_usd": 2.50,
        "cached_usd": 0.03,
        "model_in_tok": 1300,
        "parts_in_tok": 780,
        "out_tok_std": 260,
        "out_tok_opt": 65,
        "price_note": "旧2.5定価 $0.30/$2.50（2026/12/1以降APIは3.5 Flash-Liteへ自動転送・同額）",
    },
    "gemini-3.5-flash-lite": {
        "display_name": "Gemini 3.5 Flash-Lite",
        "api_model_id": "gemini-3.5-flash-lite",
        "swarm_model_id": "gemini-3.5-flash-lite",
        "vendor": "Google",
        "family": "Gemini 3.5",
        "effort": "minimal(default)",
        "in_usd": 0.30,
        "out_usd": 2.50,
        "cached_usd": 0.03,
        "model_in_tok": 1300,
        "parts_in_tok": 780,
        "out_tok_std": 180,
        "out_tok_opt": 60,
        "price_note": "公式定価 $0.30/$2.50（最安・最速ライン）",
    },
    "gemini-3-flash": {
        "display_name": "Gemini 3 Flash",
        "api_model_id": "gemini-3-flash-preview",
        "swarm_model_id": "gemini-3-flash",
        "vendor": "Google",
        "family": "Gemini 3",
        "effort": "default",
        "in_usd": 0.50,
        "out_usd": 3.00,
        "cached_usd": 0.05,
        "model_in_tok": 1300,
        "parts_in_tok": 780,
        "out_tok_std": 320,
        "out_tok_opt": 80,
        "price_note": "公式定価 $0.50/$3.00（Gemini 3 世代基準）",
    },
    "gemini-3.8-flash-tiered": {
        "display_name": "Gemini 3.8 Flash",
        "api_model_id": "gemini-3.8-flash",
        "swarm_model_id": "gemini-3.8-flash-tiered",
        "vendor": "Google",
        "family": "Gemini 3.8",
        "effort": "medium(default)",
        "in_usd": 0.75,
        "out_usd": 3.75,
        "cached_usd": 0.075,
        "in_usd_2027": 1.50,
        "out_usd_2027": 7.50,
        "model_in_tok": 1300,
        "parts_in_tok": 780,
        "out_tok_std": 380,
        "out_tok_opt": 120,
        "price_note": "2026/12/31迄50%割引 $0.75/$3.75（2027/1/1〜定価 $1.50/$7.50）",
    },
    "gemini-4-hydrogen-medium": {
        "display_name": "Gemini 4 Hydrogen",
        "api_model_id": "gemini-4-hydrogen",
        "swarm_model_id": "gemini-4-hydrogen-medium",
        "vendor": "Google",
        "family": "Gemini 4",
        "effort": "medium",
        "in_usd": 1.50,
        "out_usd": 7.50,
        "cached_usd": 0.075,
        "model_in_tok": 1350,
        "parts_in_tok": 800,
        "out_tok_std": 350,
        "out_tok_opt": 120,
        "price_note": "公式定価 $1.50/$7.50（フラット単価・無料枠あり）",
    },
    "gemini-4-neon-medium": {
        "display_name": "Gemini 4 Neon",
        "api_model_id": "gemini-4-neon",
        "swarm_model_id": "gemini-4-neon-medium",
        "vendor": "Google",
        "family": "Gemini 4",
        "effort": "medium",
        "in_usd": 3.00,
        "out_usd": 15.00,
        "cached_usd": 0.15,
        "model_in_tok": 1350,
        "parts_in_tok": 800,
        "out_tok_std": 450,
        "out_tok_opt": 160,
        "price_note": "公式定価 $3.00/$15.00（Gemini 4 中位バランス）",
    },
    "gemini-4-carbon-medium": {
        "display_name": "Gemini 4 Carbon",
        "api_model_id": "gemini-4-carbon",
        "swarm_model_id": "gemini-4-carbon-medium",
        "vendor": "Google",
        "family": "Gemini 4",
        "effort": "medium",
        "in_usd": 4.00,
        "out_usd": 20.00,
        "cached_usd": 0.20,
        "model_in_tok": 1350,
        "parts_in_tok": 800,
        "out_tok_std": 550,
        "out_tok_opt": 200,
        "price_note": "公式定価 $4.00/$20.00（2026/12/1〜通常価格・Gemini 4 最上位）",
    },
    "claude-sonnet-5-5-medium": {
        "display_name": "Claude Sonnet 5.5",
        "api_model_id": "claude-sonnet-5-5",
        "swarm_model_id": "claude-sonnet-5-5-medium",
        "vendor": "Anthropic",
        "family": "Claude 5.5",
        "effort": "medium",
        "in_usd": 2.00,
        "out_usd": 10.00,
        "cached_usd": 0.10,
        "model_in_tok": 2000,
        "parts_in_tok": 1400,
        "out_tok_std": 110,
        "out_tok_opt": 70,
        "price_note": "公式定価 $2.00/$10.00（Anthropic 主力・画像トークン実測基準）",
    },
    "claude-opus-5-5-medium": {
        "display_name": "Claude Opus 5.5",
        "api_model_id": "claude-opus-5-5",
        "swarm_model_id": "claude-opus-5-5-medium",
        "vendor": "Anthropic",
        "family": "Claude 5.5",
        "effort": "medium",
        "in_usd": 4.00,
        "out_usd": 20.00,
        "cached_usd": 0.20,
        "model_in_tok": 2000,
        "parts_in_tok": 1400,
        "out_tok_std": 120,
        "out_tok_opt": 75,
        "price_note": "公式定価 $4.00/$20.00（Anthropic 上位・画像トークン実測基準）",
    },
}

MODEL_ORDER = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash",
    "gemini-3.8-flash-tiered",
    "gemini-4-hydrogen-medium",
    "gemini-4-neon-medium",
    "gemini-4-carbon-medium",
    "claude-sonnet-5-5-medium",
    "claude-opus-5-5-medium",
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * p), 4)


def compute_roc_auroc(labels: list[int], scores: list[float]) -> dict:
    """Exact ROC curve & AUROC (trapezoidal / Mann-Whitney U) using stdlib only."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return {"auroc": 0.5, "best_thr": 0.5, "tpr_at_best": 0.0, "tnr_at_best": 0.0, "roc": []}
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    thresholds = sorted(set(scores), reverse=True)
    pts = [(0.0, 0.0, thresholds[0] + 0.01)]
    tp = fp = 0
    i = 0
    n = len(paired)
    while i < n:
        thr = paired[i][0]
        while i < n and paired[i][0] == thr:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / n_neg, tp / n_pos, thr))
    if pts[-1][0] < 1.0 or pts[-1][1] < 1.0:
        pts.append((1.0, 1.0, 0.0))

    auc = 0.0
    for a, b in zip(pts, pts[1:]):
        auc += (b[0] - a[0]) * (a[1] + b[1]) / 2.0

    best = max(pts, key=lambda x: x[1] - x[0])
    # Downsample ROC curve to <= 28 clean points
    step = max(1, len(pts) // 26)
    sampled = [pts[j] for j in range(0, len(pts), step)]
    if sampled[-1][:2] != (1.0, 1.0):
        sampled.append((1.0, 1.0, 0.0))
    return {
        "auroc": round(auc, 4),
        "best_thr": round(best[2], 4),
        "tpr_at_best": round(best[1] * 100.0, 1),
        "tnr_at_best": round((1.0 - best[0]) * 100.0, 1),
        "roc": [{"fpr": round(p[0], 4), "tpr": round(p[1], 4)} for p in sampled],
    }


def open_set_score(pred: dict) -> float:
    """Continuous open-set acceptance score in [0, 1] from decoupled VLM output."""
    inc = bool(pred.get("in_catalog", True))
    c = float(pred.get("confidence", 0.5))
    c = max(0.0, min(1.0, c))
    return round(c if inc else c * 0.45, 4)


def calc_api_cost(meta: dict, suite: str, call_rate: float = 1.0, optimized: bool = False, use_2027: bool = False) -> tuple[float, float]:
    in_tok = meta["model_in_tok"] if suite == "model_id" else meta["parts_in_tok"]
    out_tok = meta["out_tok_opt"] if optimized else meta["out_tok_std"]
    in_rate = meta.get("in_usd_2027", meta["in_usd"]) if use_2027 else meta["in_usd"]
    out_rate = meta.get("out_usd_2027", meta["out_usd"]) if use_2027 else meta["out_usd"]
    usd_1k = ((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0) * 1000.0 * call_rate
    return round(usd_1k, 2), round(usd_1k * USD_TO_JPY, 1)


def load_model_preds(model_key: str, suite: str, n_batches: int = 4) -> tuple[dict, float | None]:
    preds = {}
    times = []
    for b in range(1, n_batches + 1):
        fp = RES_DIR / suite / f"{model_key}_b{b}.json"
        if not fp.exists():
            return {}, None
        obj = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "answers" in obj:
            preds.update(obj["answers"])
            if "elapsed_sec" in obj and obj["elapsed_sec"]:
                times.append(float(obj["elapsed_sec"]))
        else:
            preds.update(obj)
    total_sec = sum(times) if len(times) == n_batches else None
    return preds, total_sec


def score_model_id_run(model_key: str, keys: dict, kit_by_id: dict) -> dict | None:
    preds, total_sec = load_model_preds(model_key, "model_id", 4)
    if len(preds) != len(keys):
        return None

    m = MODEL_REGISTRY[model_key]
    known_qids = [q for q, k in keys.items() if k["kind"] == "known"]
    unk_qids = [q for q, k in keys.items() if k["kind"] == "unknown"]

    def eval_rule(pick_fn):
        hit = hard_hit = hard_tot = uniq_hit = uniq_tot = same_ms_err = 0
        fixes = breaks = 0
        tiers = {}
        for q in known_qids:
            k = keys[q]
            p = preds[q]
            pred_id = pick_fn(k, p)
            gt_id = k["true_id"]
            ok = pred_id == gt_id
            base_ok = k["step7_top1_id"] == gt_id
            hit += int(ok)
            fixes += int(ok and not base_ok)
            breaks += int(base_ok and not ok)
            tiers.setdefault(k["eval_tier"], []).append(int(ok))
            if k["is_hard_group"]:
                hard_tot += 1
                hard_hit += int(ok)
                if not ok and pred_id in kit_by_id and kit_by_id[pred_id]["group"] == k["group"]:
                    same_ms_err += 1
            else:
                uniq_tot += 1
                uniq_hit += int(ok)
        return {
            "top1": round(hit / len(known_qids) * 100.0, 1),
            "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
            "hard_group_top1": round(hard_hit / max(1, hard_tot) * 100.0, 1),
            "unique_top1": round(uniq_hit / max(1, uniq_tot) * 100.0, 1),
            "same_ms_wrong_grade": same_ms_err,
            "total_errors": len(known_qids) - hit,
            "fixes": fixes,
            "breaks": breaks,
            "mcnemar_p": mcnemar_exact(breaks, fixes),
        }

    def best_id(k, p):
        b = str(p.get("best", "A")).strip().upper()
        return k["letter_map"].get(b, k["step7_top1_id"])

    always = eval_rule(best_id)
    margin_thr = 0.035
    cond_margin = eval_rule(lambda k, p: best_id(k, p) if k["step7_margin"] < margin_thr else k["step7_top1_id"])
    call_rate = sum(1 for q in known_qids if keys[q]["step7_margin"] < margin_thr) / len(known_qids)

    # Suit-switch hybrid (same rule as Claude 5.5 study: adopt VLM only if it switches mobile-suit group)
    def suit_switch(k, p):
        pid = best_id(k, p)
        s7 = k["step7_top1_id"]
        g_new = kit_by_id[pid]["group"] if pid in kit_by_id else "UNIQUE"
        g_old = kit_by_id[s7]["group"] if s7 in kit_by_id else "UNIQUE"
        same_suit = (g_new == g_old and g_new != "UNIQUE") or (pid == s7)
        return s7 if same_suit else pid

    hyb_suit = eval_rule(suit_switch)
    hyb_conf90 = eval_rule(lambda k, p: best_id(k, p) if (bool(p.get("in_catalog", True)) and float(p.get("confidence", 0)) >= 0.90) else k["step7_top1_id"])

    # Calibration at high confidence (>= 0.90)
    hi_ok = hi_tot = 0
    strict_acc = strict_ok = 0
    k_scores, u_scores, u_hard, u_easy = [], [], [], []
    unk_rej = 0
    for q in known_qids:
        k, p = keys[q], preds[q]
        pid = best_id(k, p)
        ok = pid == k["true_id"]
        inc = bool(p.get("in_catalog", True))
        c = float(p.get("confidence", 0.5))
        if inc and c >= 0.90:
            hi_tot += 1
            hi_ok += int(ok)
        if inc:
            strict_acc += 1
            strict_ok += int(ok)
        k_scores.append(open_set_score(p))

    for q in unk_qids:
        k, p = keys[q], preds[q]
        inc = bool(p.get("in_catalog", True))
        if not inc:
            unk_rej += 1
        else:
            strict_acc += 1
        sc = open_set_score(p)
        u_scores.append(sc)
        if k.get("difficulty") == "HARD_UNK":
            u_hard.append(sc)
        else:
            u_easy.append(sc)

    roc_all = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_scores), k_scores + u_scores)
    roc_hard = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_hard), k_scores + u_hard)
    roc_easy = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_easy), k_scores + u_easy)

    usd_all, jpy_all = calc_api_cost(m, "model_id", 1.0, False)
    usd_all_opt, jpy_all_opt = calc_api_cost(m, "model_id", 1.0, True)
    usd_cond, jpy_cond = calc_api_cost(m, "model_id", call_rate, False)
    usd_cond_opt, jpy_cond_opt = calc_api_cost(m, "model_id", call_rate, True)

    out = {
        "key": model_key,
        **m,
        "n_known": len(known_qids),
        "n_unknown": len(unk_qids),
        "call_rate_pct": round(call_rate * 100.0, 1),
        "always": always,
        "cond_margin": cond_margin,
        "suit_switch": hyb_suit,
        "hyb_conf90": hyb_conf90,
        "high_conf_ok": hi_ok,
        "high_conf_total": hi_tot,
        "strict_incat_top1": round(strict_ok / len(known_qids) * 100.0, 1),
        "strict_precision": round(strict_ok / max(1, strict_acc) * 100.0, 1),
        "open_set": {
            **roc_all,
            "hard_unk_auroc": roc_hard["auroc"],
            "easy_unk_auroc": roc_easy["auroc"],
            "direct_unk_rejected": unk_rej,
            "direct_unk_tnr": round(unk_rej / len(unk_qids) * 100.0, 1),
            "known_scores": k_scores,
            "unk_scores": u_scores,
        },
        "api_cost": {
            "in_tokens": m["model_in_tok"],
            "out_tokens_std": m["out_tok_std"],
            "out_tokens_opt": m["out_tok_opt"],
            "always_usd_1k": usd_all,
            "always_jpy_1k": jpy_all,
            "always_opt_usd_1k": usd_all_opt,
            "always_opt_jpy_1k": jpy_all_opt,
            "cond_usd_1k": usd_cond,
            "cond_jpy_1k": jpy_cond,
            "cond_opt_usd_1k": usd_cond_opt,
            "cond_opt_jpy_1k": jpy_cond_opt,
        },
        "measured_sec_per_query": round(total_sec / len(keys), 2) if total_sec else None,
    }
    if "in_usd_2027" in m:
        u27, j27 = calc_api_cost(m, "model_id", 1.0, False, use_2027=True)
        u27c, j27c = calc_api_cost(m, "model_id", call_rate, False, use_2027=True)
        out["api_cost"]["always_jpy_1k_2027"] = j27
        out["api_cost"]["cond_jpy_1k_2027"] = j27c
        out["api_cost"]["always_usd_1k_2027"] = u27
        out["api_cost"]["cond_usd_1k_2027"] = u27c
    return out


def score_parts_id_run(model_key: str, keys: dict) -> dict | None:
    preds, total_sec = load_model_preds(model_key, "parts_id", 4)
    if len(preds) != len(keys):
        return None

    m = MODEL_REGISTRY[model_key]
    known_qids = [q for q, k in keys.items() if k["kind"] == "known"]
    unk_qids = [q for q, k in keys.items() if k["kind"] == "unknown"]

    def best_id(k, p):
        b = str(p.get("best", "A")).strip().upper()
        return k["letter_map"].get(b, k["p5_top1_id"])

    def eval_rule(pick_fn):
        hit = fixes = breaks = in_cand_hit = in_cand_tot = 0
        tiers, cats = {}, {}
        for q in known_qids:
            k, p = keys[q], preds[q]
            pid = pick_fn(k, p)
            ok = pid == k["true_id"]
            base_ok = k["p5_top1_id"] == k["true_id"]
            hit += int(ok)
            fixes += int(ok and not base_ok)
            breaks += int(base_ok and not ok)
            if k["gt_letter"] is not None:
                in_cand_tot += 1
                in_cand_hit += int(ok)
            tiers.setdefault(k["primary_tier"], []).append(int(ok))
            cats.setdefault(k["category"], []).append(int(ok))
        return {
            "top1": round(hit / len(known_qids) * 100.0, 1),
            "in_cand_acc": round(in_cand_hit / max(1, in_cand_tot) * 100.0, 1),
            "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
            "cats": {c: round(sum(v) / len(v) * 100.0, 1) for c, v in sorted(cats.items())},
            "fixes": fixes,
            "breaks": breaks,
            "mcnemar_p": mcnemar_exact(breaks, fixes),
        }

    always = eval_rule(best_id)
    margin_thr = 0.035
    cond_margin = eval_rule(lambda k, p: best_id(k, p) if k["p5_margin"] < margin_thr else k["p5_top1_id"])
    call_rate = sum(1 for q in known_qids if keys[q]["p5_margin"] < margin_thr) / len(known_qids)

    strict_acc = strict_ok = unk_rej = 0
    k_scores, u_scores, u_hard, u_easy = [], [], [], []
    for q in known_qids:
        k, p = keys[q], preds[q]
        ok = best_id(k, p) == k["true_id"]
        inc = bool(p.get("in_catalog", True))
        if inc:
            strict_acc += 1
            strict_ok += int(ok)
        k_scores.append(open_set_score(p))

    for q in unk_qids:
        k, p = keys[q], preds[q]
        inc = bool(p.get("in_catalog", True))
        if not inc:
            unk_rej += 1
        else:
            strict_acc += 1
        sc = open_set_score(p)
        u_scores.append(sc)
        if k.get("difficulty") == "HARD_UNK":
            u_hard.append(sc)
        else:
            u_easy.append(sc)

    roc_all = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_scores), k_scores + u_scores)
    roc_hard = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_hard), k_scores + u_hard)
    roc_easy = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_easy), k_scores + u_easy)

    usd_all, jpy_all = calc_api_cost(m, "parts_id", 1.0, False)
    usd_all_opt, jpy_all_opt = calc_api_cost(m, "parts_id", 1.0, True)
    usd_cond, jpy_cond = calc_api_cost(m, "parts_id", call_rate, False)
    usd_cond_opt, jpy_cond_opt = calc_api_cost(m, "parts_id", call_rate, True)

    out = {
        "key": model_key,
        **m,
        "n_known": len(known_qids),
        "n_unknown": len(unk_qids),
        "call_rate_pct": round(call_rate * 100.0, 1),
        "always": always,
        "cond_margin": cond_margin,
        "strict_incat_top1": round(strict_ok / len(known_qids) * 100.0, 1),
        "strict_precision": round(strict_ok / max(1, strict_acc) * 100.0, 1),
        "open_set": {
            **roc_all,
            "hard_unk_auroc": roc_hard["auroc"],
            "easy_unk_auroc": roc_easy["auroc"],
            "direct_unk_rejected": unk_rej,
            "direct_unk_tnr": round(unk_rej / len(unk_qids) * 100.0, 1),
            "known_scores": k_scores,
            "unk_scores": u_scores,
        },
        "api_cost": {
            "in_tokens": m["parts_in_tok"],
            "out_tokens_std": m["out_tok_std"],
            "out_tokens_opt": m["out_tok_opt"],
            "always_usd_1k": usd_all,
            "always_jpy_1k": jpy_all,
            "always_opt_usd_1k": usd_all_opt,
            "always_opt_jpy_1k": jpy_all_opt,
            "cond_usd_1k": usd_cond,
            "cond_jpy_1k": jpy_cond,
            "cond_opt_usd_1k": usd_cond_opt,
            "cond_opt_jpy_1k": jpy_cond_opt,
        },
        "measured_sec_per_query": round(total_sec / len(keys), 2) if total_sec else None,
    }
    if "in_usd_2027" in m:
        u27, j27 = calc_api_cost(m, "parts_id", 1.0, False, use_2027=True)
        u27c, j27c = calc_api_cost(m, "parts_id", call_rate, False, use_2027=True)
        out["api_cost"]["always_jpy_1k_2027"] = j27
        out["api_cost"]["cond_jpy_1k_2027"] = j27c
        out["api_cost"]["always_usd_1k_2027"] = u27
        out["api_cost"]["cond_usd_1k_2027"] = u27c
    return out


def main():
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    kit_by_id = {k["id"]: k for k in bench["kits"]}

    model_keys = json.loads((KEY_DIR / "model_id_keys.json").read_text(encoding="utf-8"))
    parts_keys = json.loads((KEY_DIR / "parts_id_keys.json").read_text(encoding="utf-8"))

    model_rows = []
    parts_rows = []
    for mk in MODEL_ORDER:
        mr = score_model_id_run(mk, model_keys, kit_by_id)
        if mr:
            model_rows.append(mr)
        pr = score_parts_id_run(mk, parts_keys)
        if pr:
            parts_rows.append(pr)

    RAW_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    # Archive raw blind predictions into experiments/multimodel_vlm/raw/ for full auditability
    for suite in ("model_id", "parts_id"):
        sdir = RES_DIR / suite
        if sdir.exists():
            dst_dir = RAW_SAVE_DIR / "raw" / suite
            dst_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(sdir.glob("*.json")):
                (dst_dir / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    # Save stripped summary (without huge score arrays) + full benchmark_data merge
    payload = {
        "date": "2026-12-06",
        "execution_basis": "Antigravity プラン容量（Swarm モデル固定ワーカー）にて完全ブラインド実測",
        "cost_basis": "2026年12月6日時点の Google AI Studio / Anthropic 公式 API 定価（1 USD = 150 JPY 換算）",
        "usd_to_jpy": USD_TO_JPY,
        "model_id_protocol": {
            "n_known": 100,
            "n_unknown": 20,
            "candidate_rule": "Step 7 Top-3 ∪ 同一機体グループ（候補再現率 96.0%・平均4.67候補・Claude 13構成と完全同一条件）",
            "sheet_size": "1456×780 px（左: クエリ / 右: 候補A〜J 各3視点）",
            "margin_thr": 0.035,
            "baseline_top1": 86.0,
        },
        "parts_id_protocol": {
            "n_known": 80,
            "n_unknown": 20,
            "candidate_rule": "P-Step 5 Top-3（再現率 90.0%）＋ 4方向回転視覚類似2候補（計5候補 A〜E）",
            "sheet_size": "1280×660 px（左: 単体クエリ / 右: 候補A〜E 原寸260×260ランナー切り出し）",
            "margin_thr": 0.035,
            "baseline_top1": 80.0,
        },
        "model_id_rows": model_rows,
        "parts_id_rows": parts_rows,
    }
    (RAW_SAVE_DIR / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SUITE A: MODEL-ID (100 known + 20 unknown) ===")
    for r in model_rows:
        print(
            f"  {r['display_name']:22s} ({r['api_model_id']:24s}) | "
            f"Always={r['always']['top1']:5.1f}% Cond={r['cond_margin']['top1']:5.1f}% Suit={r['suit_switch']['top1']:5.1f}% | "
            f"Hard={r['always']['hard_group_top1']:4.1f}% SameMS={r['always']['same_ms_wrong_grade']:2d} | "
            f"AUC={r['open_set']['auroc']:.3f} (Unk {r['open_set']['direct_unk_rejected']:2d}/20) | "
            f"All ¥{r['api_cost']['always_jpy_1k']:6.1f} / Cond ¥{r['api_cost']['cond_jpy_1k']:6.1f}/1k"
        )

    print("\n=== SUITE B: PARTS-ID (80 known + 20 unknown) ===")
    for r in parts_rows:
        print(
            f"  {r['display_name']:22s} ({r['api_model_id']:24s}) | "
            f"Always={r['always']['top1']:5.1f}% Cond={r['cond_margin']['top1']:5.1f}% InCand={r['always']['in_cand_acc']:5.1f}% | "
            f"AUC={r['open_set']['auroc']:.3f} (Unk {r['open_set']['direct_unk_rejected']:2d}/20) | "
            f"All ¥{r['api_cost']['always_jpy_1k']:6.1f} / Cond ¥{r['api_cost']['cond_jpy_1k']:6.1f}/1k"
        )


if __name__ == "__main__":
    main()
