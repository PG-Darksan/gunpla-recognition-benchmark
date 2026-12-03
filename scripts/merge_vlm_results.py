#!/usr/bin/env python3
"""
Score and merge all 440 blind Gemini multimodal benchmark evaluations into
data/benchmark_results.json and docs/data/benchmark_data.json:
  - Gemini Flash Direct-100 (No Vector Search, 4 catalog sheets -> 100 queries)
  - Gemini Pro   Direct-100 (No Vector Search, 4 catalog sheets -> 100 queries)
  - Gemini Flash Pattern C  (Step 7 Top-5 blind 2nd-stage, 100 known + 20 unknown)
  - Gemini Pro   Pattern C  (Step 7 Top-5 blind 2nd-stage, 100 known + 20 unknown)
  - Hybrid Margin-Triggered Pattern C (Step 7 + Gemini Flash / Pro only when Margin < 0.025)
Includes exact measured latencies, official Gemini API image-tile token budgets,
and per-1,000-query cost estimates (Standard / Context-Cached / Conditional).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
VLM_DIR = DATA_DIR / "vlm_results"
KEYS_FILE = Path("/tmp/vlm_secret_keys/keys.json")

# Official Google AI Studio Gemini 2.5 API Pricing (USD per 1M tokens) & JPY rate
USD_TO_JPY = 150.0
RATES = {
    "flash": {"in": 0.30, "cached": 0.03, "out": 2.50},
    "pro": {"in": 1.25, "cached": 0.125, "out": 10.00},
}

# Measured wall-clock durations (seconds) across parallel 20-query subagent batches
MEASURED_SEC = {
    "flash_d100": [150, 234, 272, 185, 177],        # 5 batches x 20 queries = 100
    "pro_d100": [317, 601, 458, 406, 663],          # 5 batches x 20 queries = 100
    "flash_pc": [151, 253, 257, 179, 183, 241],     # 6 batches x 20 sheets = 120
    "pro_pc": [582, 907, 569, 502, 361, 743],       # 6 batches x 20 sheets = 120
}


def cost_per_1k_jpy(tier: str, in_tok: int, cached_tok: int, out_tok: int, call_rate: float = 1.0) -> float:
    r = RATES[tier]
    usd_per_call = (in_tok * r["in"] + cached_tok * r["cached"] + out_tok * r["out"]) / 1_000_000.0
    return round(usd_per_call * 1000.0 * call_rate * USD_TO_JPY, 1)


def score_direct100(prefix: str, keys: dict, meta_by_id: dict) -> dict:
    num_to_kid = keys["direct_100_catalog"]
    eval_key = keys["direct_100_eval"]
    preds = {}
    for i in range(1, 6):
        preds.update(json.loads((VLM_DIR / f"{prefix}_d100_b{i}.json").read_text()))
    assert len(preds) == 100

    hit, hard_hit, hard_tot, uniq_hit, uniq_tot, same_ms_err = 0, 0, 0, 0, 0, 0
    tiers = {}
    for ek, info in eval_key.items():
        p_num = str(preds[ek]).lstrip("#").zfill(2)
        if p_num == "0100":
            p_num = "100"
        pred_id = num_to_kid.get(p_num)
        gt_id = info["kit_id"]
        m = meta_by_id[gt_id]
        ok = pred_id == gt_id
        hit += int(ok)
        tiers.setdefault(m["eval_tier"], []).append(ok)
        if m["is_hard_group"]:
            hard_tot += 1
            hard_hit += int(ok)
            if not ok and pred_id and meta_by_id[pred_id]["group"] == m["group"]:
                same_ms_err += 1
        else:
            uniq_tot += 1
            uniq_hit += int(ok)

    secs = MEASURED_SEC[f"{prefix}_d100"]
    avg_s = round(sum(secs) / 100.0, 1)
    return {
        "top1": round(hit, 1),
        "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
        "hard_group_top1": round(hard_hit / max(1, hard_tot) * 100.0, 1),
        "unique_top1": round(uniq_hit / max(1, uniq_tot) * 100.0, 1),
        "same_ms_wrong_grade": same_ms_err,
        "total_errors": 100 - hit,
        "measured_sec_per_query": avg_s,
    }


def score_pattern_c(prefix: str, keys: dict, meta_by_id: dict) -> dict:
    pc_keys = keys["pattern_c"]
    preds = {}
    for i in range(1, 7):
        preds.update(json.loads((VLM_DIR / f"{prefix}_pc_b{i}.json").read_text()))
    assert len(preds) == 120

    def eval_pred_fn(fn):
        hit, hard_hit, hard_tot, uniq_hit, uniq_tot, same_ms_err = 0, 0, 0, 0, 0, 0
        tiers = {}
        for q, k in pc_keys.items():
            if k["kind"] != "known":
                continue
            p = preds[q]
            pred_id = fn(k, p)
            gt_id = k["true_id"]
            ok = pred_id == gt_id
            hit += int(ok)
            tiers.setdefault(k["eval_tier"], []).append(ok)
            if k["is_hard_group"]:
                hard_tot += 1
                hard_hit += int(ok)
                if not ok and meta_by_id[pred_id]["group"] == k["group"]:
                    same_ms_err += 1
            else:
                uniq_tot += 1
                uniq_hit += int(ok)
        return {
            "top1": round(hit, 1),
            "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
            "hard_group_top1": round(hard_hit / max(1, hard_tot) * 100.0, 1),
            "unique_top1": round(uniq_hit / max(1, uniq_tot) * 100.0, 1),
            "same_ms_wrong_grade": same_ms_err,
            "total_errors": 100 - hit,
        }

    always = eval_pred_fn(lambda k, p: k["letter_map"][p["best"]])
    cond_margin = eval_pred_fn(lambda k, p: k["letter_map"][p["best"]] if k["base_margin"] < 0.025 else k["step7_top1_id"])
    conf_thr = 0.90 if prefix == "flash" else 0.85
    cond_conf = eval_pred_fn(lambda k, p: k["letter_map"][p["best"]] if p["conf"] >= conf_thr else k["step7_top1_id"])
    call_rate = sum(1 for k in pc_keys.values() if k["kind"] == "known" and k["base_margin"] < 0.025) / 100.0

    # Open-set evaluation (100 Known vs 20 Unknowns)
    k_conf, u_conf, u_easy, u_hard = [], [], [], []
    k_acc_in, u_rej_out = 0, 0
    for q in sorted(pc_keys.keys()):
        k = pc_keys[q]
        p = preds[q]
        c = float(p["conf"])
        if k["kind"] == "known":
            k_conf.append(c)
            if p["in_catalog"]:
                k_acc_in += 1
        else:
            u_conf.append(c)
            if k["difficulty"] == "HARD_UNK":
                u_hard.append(c)
            else:
                u_easy.append(c)
            if not p["in_catalog"]:
                u_rej_out += 1

    y = np.concatenate([np.ones(len(k_conf)), np.zeros(len(u_conf))])
    scores = np.concatenate([k_conf, u_conf])
    auc_all = float(roc_auc_score(y, scores))
    auc_easy = float(roc_auc_score(np.concatenate([np.ones(len(k_conf)), np.zeros(len(u_easy))]), np.concatenate([k_conf, u_easy])))
    auc_hard = float(roc_auc_score(np.concatenate([np.ones(len(k_conf)), np.zeros(len(u_hard))]), np.concatenate([k_conf, u_hard])))
    fpr, tpr, thrs = roc_curve(y, scores)
    best_i = int(np.argmax(tpr - fpr))
    idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr))).astype(int)

    secs = MEASURED_SEC[f"{prefix}_pc"]
    avg_s = round(sum(secs) / 120.0, 1)

    return {
        "always_on": always,
        "margin_triggered": {**cond_margin, "call_rate_pct": round(call_rate * 100.0, 1)},
        "conf_gated": {**cond_conf, "conf_thr": conf_thr},
        "measured_sec_per_query": avg_s,
        "open_set": {
            "auroc": round(auc_all, 4),
            "easy_unk_auroc": round(auc_easy, 4),
            "hard_unk_auroc": round(auc_hard, 4),
            "best_thr": round(float(thrs[best_i]), 4),
            "tpr_at_best": round(float(tpr[best_i]) * 100.0, 1),
            "tnr_at_best": round(float(1.0 - fpr[best_i]) * 100.0, 1),
            "direct_known_tpr": round(k_acc_in / len(k_conf) * 100.0, 1),
            "direct_unk_tnr": round(u_rej_out / len(u_conf) * 100.0, 1),
            "direct_unk_rejected": u_rej_out,
            "roc": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx],
            "known_scores": [round(x, 4) for x in k_conf],
            "unk_scores": [round(x, 4) for x in u_conf],
        },
    }


def main():
    keys = json.loads(KEYS_FILE.read_text())
    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text())
    meta_by_id = {m["id"]: m for m in meta["catalog"]}

    res_path = DATA_DIR / "benchmark_results.json"
    summary = json.loads(res_path.read_text())

    f_d100 = score_direct100("flash", keys, meta_by_id)
    p_d100 = score_direct100("pro", keys, meta_by_id)
    f_pc = score_pattern_c("flash", keys, meta_by_id)
    p_pc = score_pattern_c("pro", keys, meta_by_id)

    step7 = summary["ablation"][-1]
    call_rate = p_pc["margin_triggered"]["call_rate_pct"] / 100.0

    # Token calculations based on official Google AI Studio image tile rules:
    # - Direct-100: 4 catalog grids (1600x1980 -> 3x3=9 tiles x 258 = 2,322 tok each -> 9,288 tok)
    #               + 1 query image (680x680 -> 1 tile = 258 tok) + ~250 text prompt = 9,796 (~9,800) input tok
    # - Pattern C:  1 contact sheet (1580x580 -> 3x1=3 tiles x 258 = 774 tok)
    #               + ~276 text prompt = 1,050 input tok
    # - Output tokens: JSON (~40 tok) + reasoning/thinking tokens (Flash ~350-450 tok; Pro ~900-1,100 tok;
    #   Flash thinkingBudget=0 mode ~50 tok)
    comparison_rows = [
        {
            "key": "step7_vec",
            "name": "Step 7 ベクトル検索のみ（SigLIP 2+1＋3面＋DINOv2パッチ＆Lab）",
            "mode": "ベクトル検索",
            "top1": step7["top1"],
            "tiers": {k: v["top1"] for k, v in step7["tiers"].items()},
            "hard_group_top1": step7["hard_group_top1"],
            "same_ms_wrong_grade": step7["same_ms_wrong_grade"],
            "open_set_auroc": summary["open_set"]["combined_conf"]["auroc"],
            "open_set_hard_auroc": summary["open_set"]["breakdown"]["hard_unk_auroc"],
            "measured_sec": 3.2,
            "api_latency_note": "GPU ~0.09s / CPU ~3.2s",
            "in_tokens": 0,
            "out_tokens": 0,
            "cost_1k_jpy_std": 0.0,
            "cost_1k_jpy_opt": 0.0,
            "opt_note": "自前推論のみ（API費 ¥0）",
        },
        {
            "key": "gemini_flash_direct100",
            "name": "Gemini Flash 単独（ベクトル検索なし・カタログ100枚直接照合）",
            "mode": "VLM単独 (100枚)",
            "top1": f_d100["top1"],
            "tiers": f_d100["tiers"],
            "hard_group_top1": f_d100["hard_group_top1"],
            "same_ms_wrong_grade": f_d100["same_ms_wrong_grade"],
            "open_set_auroc": None,
            "open_set_hard_auroc": None,
            "measured_sec": f_d100["measured_sec_per_query"],
            "api_latency_note": f"実測 {f_d100['measured_sec_per_query']}s/件（単発API目安 3〜6s）",
            "in_tokens": 9800,
            "out_tokens": 450,
            "cost_1k_jpy_std": cost_per_1k_jpy("flash", 9800, 0, 450, 1.0),
            "cost_1k_jpy_opt": cost_per_1k_jpy("flash", 512, 9288, 450, 1.0),
            "opt_note": "カタログ4枚 Context Caching 適用時",
        },
        {
            "key": "gemini_pro_direct100",
            "name": "Gemini Pro 単独（ベクトル検索なし・カタログ100枚直接照合）",
            "mode": "VLM単独 (100枚)",
            "top1": p_d100["top1"],
            "tiers": p_d100["tiers"],
            "hard_group_top1": p_d100["hard_group_top1"],
            "same_ms_wrong_grade": p_d100["same_ms_wrong_grade"],
            "open_set_auroc": None,
            "open_set_hard_auroc": None,
            "measured_sec": p_d100["measured_sec_per_query"],
            "api_latency_note": f"実測 {p_d100['measured_sec_per_query']}s/件（単発API目安 8〜16s）",
            "in_tokens": 9800,
            "out_tokens": 1100,
            "cost_1k_jpy_std": cost_per_1k_jpy("pro", 9800, 0, 1100, 1.0),
            "cost_1k_jpy_opt": cost_per_1k_jpy("pro", 512, 9288, 1100, 1.0),
            "opt_note": "カタログ4枚 Context Caching 適用時",
        },
        {
            "key": "gemini_flash_pc_all",
            "name": "Pattern C：Step 7 Top-5 ＋ Gemini Flash 全件2段階照合",
            "mode": "2段階 (全件)",
            "top1": f_pc["always_on"]["top1"],
            "tiers": f_pc["always_on"]["tiers"],
            "hard_group_top1": f_pc["always_on"]["hard_group_top1"],
            "same_ms_wrong_grade": f_pc["always_on"]["same_ms_wrong_grade"],
            "open_set_auroc": f_pc["open_set"]["auroc"],
            "open_set_hard_auroc": f_pc["open_set"]["hard_unk_auroc"],
            "measured_sec": f_pc["measured_sec_per_query"],
            "api_latency_note": f"実測 {f_pc['measured_sec_per_query']}s/件（単発API目安 1.5〜3s）",
            "in_tokens": 1050,
            "out_tokens": 350,
            "cost_1k_jpy_std": cost_per_1k_jpy("flash", 1050, 0, 350, 1.0),
            "cost_1k_jpy_opt": cost_per_1k_jpy("flash", 1050, 0, 60, 1.0),
            "opt_note": "thinkingBudget=0（高速JSON出力）時",
        },
        {
            "key": "gemini_pro_pc_all",
            "name": "Pattern C：Step 7 Top-5 ＋ Gemini Pro 全件2段階照合",
            "mode": "2段階 (全件)",
            "top1": p_pc["always_on"]["top1"],
            "tiers": p_pc["always_on"]["tiers"],
            "hard_group_top1": p_pc["always_on"]["hard_group_top1"],
            "same_ms_wrong_grade": p_pc["always_on"]["same_ms_wrong_grade"],
            "open_set_auroc": p_pc["open_set"]["auroc"],
            "open_set_hard_auroc": p_pc["open_set"]["hard_unk_auroc"],
            "measured_sec": p_pc["measured_sec_per_query"],
            "api_latency_note": f"実測 {p_pc['measured_sec_per_query']}s/件（単発API目安 5〜12s）",
            "in_tokens": 1050,
            "out_tokens": 900,
            "cost_1k_jpy_std": cost_per_1k_jpy("pro", 1050, 0, 900, 1.0),
            "cost_1k_jpy_opt": cost_per_1k_jpy("pro", 1050, 0, 400, 1.0),
            "opt_note": "thinkingBudget 低設定時",
        },
        {
            "key": "gemini_flash_pc_hybrid",
            "name": "【高コスパ推奨】Step 7 ＋ Gemini Flash 条件発動（僅差45%のみ発動）",
            "mode": "2段階 (条件発動)",
            "top1": f_pc["margin_triggered"]["top1"],
            "tiers": f_pc["margin_triggered"]["tiers"],
            "hard_group_top1": f_pc["margin_triggered"]["hard_group_top1"],
            "same_ms_wrong_grade": f_pc["margin_triggered"]["same_ms_wrong_grade"],
            "open_set_auroc": f_pc["open_set"]["auroc"],
            "open_set_hard_auroc": f_pc["open_set"]["hard_unk_auroc"],
            "measured_sec": round(f_pc["measured_sec_per_query"] * call_rate, 1),
            "api_latency_note": f"実測平均 {round(f_pc['measured_sec_per_query'] * call_rate, 1)}s/件（API目安 0.8〜1.5s）",
            "in_tokens": int(1050 * call_rate),
            "out_tokens": int(350 * call_rate),
            "cost_1k_jpy_std": cost_per_1k_jpy("flash", 1050, 0, 350, call_rate),
            "cost_1k_jpy_opt": cost_per_1k_jpy("flash", 1050, 0, 60, call_rate),
            "opt_note": f"僅差 {int(call_rate*100)}%発動 ＋ thinkingBudget=0 時",
        },
        {
            "key": "gemini_pro_pc_hybrid",
            "name": "【最高精度推奨】Step 7 ＋ Gemini Pro 条件発動（僅差45%のみ発動）",
            "mode": "2段階 (条件発動)",
            "top1": p_pc["margin_triggered"]["top1"],
            "tiers": p_pc["margin_triggered"]["tiers"],
            "hard_group_top1": p_pc["margin_triggered"]["hard_group_top1"],
            "same_ms_wrong_grade": p_pc["margin_triggered"]["same_ms_wrong_grade"],
            "open_set_auroc": p_pc["open_set"]["auroc"],
            "open_set_hard_auroc": p_pc["open_set"]["hard_unk_auroc"],
            "measured_sec": round(p_pc["measured_sec_per_query"] * call_rate, 1),
            "api_latency_note": f"実測平均 {round(p_pc['measured_sec_per_query'] * call_rate, 1)}s/件（API目安 2.5〜5.5s）",
            "in_tokens": int(1050 * call_rate),
            "out_tokens": int(900 * call_rate),
            "cost_1k_jpy_std": cost_per_1k_jpy("pro", 1050, 0, 900, call_rate),
            "cost_1k_jpy_opt": cost_per_1k_jpy("pro", 1050, 0, 400, call_rate),
            "opt_note": f"僅差 {int(call_rate*100)}%発動 ＋ thinkingBudget 低設定時",
        },
    ]

    summary["vlm_benchmark"] = {
        "protocol": {
            "evaluator": "Antigravity 内蔵 Gemini マルチモーダルモデル（Flash ティア / Pro ティア）による完全ブラインド実測",
            "external_apis_note": "Claude（Anthropic）および GPT（OpenAI）は本環境にAPIキー未設定のため実測対象外。同一のブラインドコンタクトシートを公式APIで計測できる scripts/eval_external_vlms.py を同梱。",
            "pricing_basis": {
                "usd_jpy": USD_TO_JPY,
                "image_tile_rule": "≤384×384px = 258 tok / 超過時は 768×768px タイル × 258 tok（Google AI Studio 公式仕様）",
                "flash_rates_usd_1m": RATES["flash"],
                "pro_rates_usd_1m": RATES["pro"],
            },
            "call_rate_pct": p_pc["margin_triggered"]["call_rate_pct"],
        },
        "rows": comparison_rows,
        "flash_direct100": f_d100,
        "pro_direct100": p_d100,
        "flash_pattern_c": f_pc,
        "pro_pattern_c": p_pc,
    }

    # Add Gemini Flash & Pro ROC curves into open_set so Section 05/06 ROC chart plots them side-by-side!
    summary["open_set"]["gemini_flash_pc"] = f_pc["open_set"]
    summary["open_set"]["gemini_pro_pc"] = p_pc["open_set"]

    res_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (ROOT / "docs" / "data" / "benchmark_data.json").write_text(json.dumps(summary, ensure_ascii=False))

    print("\n================ GEMINI VLM COMPLETE SUMMARY ================")
    for r in comparison_rows:
        t = r["tiers"]
        auc_s = f"{r['open_set_auroc']:.3f}" if r["open_set_auroc"] is not None else "  —  "
        print(
            f"  {r['mode']:14s} | {r['name'][:36]:36s} | Top1={r['top1']:5.1f}% | "
            f"T1={t['T1_pose']:3.0f} T2={t['T2_closeup']:3.0f} T3={t['T3_wild_bg']:3.0f} T4={t['T4_hard_deg']:3.0f} | "
            f"Hard={r['hard_group_top1']:4.1f}% SameMS={r['same_ms_wrong_grade']:2d} | AUC={auc_s} | "
            f"Sec={r['measured_sec']:4.1f}s | In={r['in_tokens']:5d} Out={r['out_tokens']:4d} | "
            f"¥{r['cost_1k_jpy_std']:6.1f} (opt ¥{r['cost_1k_jpy_opt']:6.1f})/1k"
        )


if __name__ == "__main__":
    main()
