#!/usr/bin/env python3
"""
Auditable blind VLM scorer for both Advanced Optimization suites:
  - Parts-ID P-Opt 6 (flash_aligned5, pro_aligned5, flash_aligned8)
  - Model-ID M-Opt 6 (flash_mv2_top5, pro_mv2_top5)

Computes Forced-Choice Top-1, Strict In-Catalog Top-1, Low-Margin Conditional Gating,
Open-Set AUROC (Overall / Hard / Easy), Unknown Rejection, Tier/Category/Cluster metrics,
and Google AI Studio Gemini 2.5 token & JPY/1k query cost estimates.
"""
import argparse
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PARTS_VLM_DIR = ROOT / "data" / "parts_bench" / "advanced_opt" / "vlm_results"
PARTS_KEYS_PATH = Path("/tmp/parts_vlm_opt_keys/keys.json")
MODEL_VLM_DIR = ROOT / "data" / "model_opt" / "vlm_results"
MODEL_KEYS_PATH = Path("/tmp/model_vlm_opt_keys/keys.json")

# Google AI Studio Gemini 2.5 Standard Pricing (USD / 1M tokens) at 1 USD = 150 JPY
PRICING = {
    "flash": {"in": 0.30, "out": 2.50, "out_tok_std": 280, "out_tok_opt": 65},
    "pro": {"in": 1.25, "out": 10.00, "out_tok_std": 520, "out_tok_opt": 160},
}


def cost_1k_jpy(model_tier: str, in_tok: int, call_rate: float = 1.0, optimized: bool = False) -> float:
    p = PRICING[model_tier]
    out_tok = p["out_tok_opt"] if optimized else p["out_tok_std"]
    usd_per_1k = ((in_tok * p["in"] + out_tok * p["out"]) / 1_000_000.0) * 1000.0 * call_rate
    return round(usd_per_1k * 150.0, 1)


def score_parts_run(tag: str, keys: dict, model_tier: str, img_tiles: int, margin_thr: float = 0.035) -> dict | None:
    preds = {}
    for b in range(1, 6):
        fp = PARTS_VLM_DIR / f"{tag}_b{b}.json"
        if not fp.exists():
            return None
        preds.update(json.loads(fp.read_text(encoding="utf-8")))
    assert len(preds) == len(keys), f"{tag}: expected {len(keys)}, got {len(preds)}"

    n_known = sum(1 for m in keys.values() if m["kind"] == "known")
    n_unk = sum(1 for m in keys.values() if m["kind"] == "unknown")
    fc_ok = dir_ok = unk_rej = vec_ok = 0
    tiers, cats = {}, {}
    y_all, s_all = [], []
    y_hard, s_hard, y_easy, s_easy = [], [], [], []
    cond_ok = cond_called = 0
    cond_tiers, cond_cats = {}, {}
    strict_accepted = strict_correct = 0

    for qc, meta in keys.items():
        pr = preds[qc]
        bc = str(pr["best_choice"]).strip().upper()
        inc = bool(pr["in_catalog"])
        conf = float(pr["match_conf"])
        score = conf if inc else conf * 0.45

        if meta["kind"] == "known":
            gt = meta["gt_letter"]
            ok_fc = (bc == gt)
            ok_dir = (inc and bc == gt)
            ok_vec = (meta["vec_top1_id"] == meta["true_id"])
            fc_ok += int(ok_fc)
            dir_ok += int(ok_dir)
            vec_ok += int(ok_vec)
            if inc:
                strict_accepted += 1
                strict_correct += int(ok_dir)
            tiers.setdefault(meta["primary_tier"], []).append(int(ok_fc))
            cats.setdefault(meta["category"], []).append(int(ok_fc))

            use_vlm = meta["vec_margin"] < margin_thr
            if use_vlm:
                cond_called += 1
                ok_c = ok_fc
            else:
                ok_c = ok_vec
            cond_ok += int(ok_c)
            cond_tiers.setdefault(meta["primary_tier"], []).append(int(ok_c))
            cond_cats.setdefault(meta["category"], []).append(int(ok_c))

            y_all.append(1)
            s_all.append(score)
            y_hard.append(1)
            s_hard.append(score)
            y_easy.append(1)
            s_easy.append(score)
        else:
            unk_rej += int(not inc)
            if inc:
                strict_accepted += 1
            y_all.append(0)
            s_all.append(score)
            if meta.get("difficulty") == "HARD_UNK":
                y_hard.append(0)
                s_hard.append(score)
            else:
                y_easy.append(0)
                s_easy.append(score)

    in_tok = img_tiles * 258 + 260
    call_rate = cond_called / max(1, n_known)

    return {
        "tag": tag,
        "model_tier": model_tier,
        "n_known": n_known,
        "n_unk": n_unk,
        "vec_top1": round(vec_ok / n_known * 100.0, 1),
        "always_top1": round(fc_ok / n_known * 100.0, 1),
        "always_correct": fc_ok,
        "strict_incat_top1": round(dir_ok / n_known * 100.0, 1),
        "strict_precision": round(strict_correct / max(1, strict_accepted) * 100.0, 1),
        "strict_accepted": strict_accepted,
        "strict_wrong": strict_accepted - strict_correct,
        "cond_margin_thr": margin_thr,
        "cond_call_count": cond_called,
        "cond_call_rate_pct": round(call_rate * 100.0, 1),
        "cond_top1": round(cond_ok / n_known * 100.0, 1),
        "cond_correct": cond_ok,
        "unk_rejected": unk_rej,
        "unk_rejected_pct": round(unk_rej / n_unk * 100.0, 1),
        "auroc": round(float(roc_auc_score(y_all, s_all)), 3),
        "hard_unk_auroc": round(float(roc_auc_score(y_hard, s_hard)), 3),
        "easy_unk_auroc": round(float(roc_auc_score(y_easy, s_easy)), 3),
        "always_tiers": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(tiers.items())},
        "always_categories": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(cats.items())},
        "cond_tiers": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(cond_tiers.items())},
        "cond_categories": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(cond_cats.items())},
        "in_tokens": in_tok,
        "out_tokens_std": PRICING[model_tier]["out_tok_std"],
        "cost_1k_always_std": cost_1k_jpy(model_tier, in_tok, 1.0, False),
        "cost_1k_always_opt": cost_1k_jpy(model_tier, in_tok, 1.0, True),
        "cost_1k_cond_std": cost_1k_jpy(model_tier, in_tok, call_rate, False),
        "cost_1k_cond_opt": cost_1k_jpy(model_tier, in_tok, call_rate, True),
    }


def score_model_run(tag: str, keys: dict, kits_by_id: dict, model_tier: str, img_tiles: int = 3) -> dict | None:
    preds = {}
    for b in range(1, 7):
        fp = MODEL_VLM_DIR / f"{tag}_b{b}.json"
        if not fp.exists():
            return None
        preds.update(json.loads(fp.read_text(encoding="utf-8")))
    assert len(preds) == len(keys), f"{tag}: expected {len(keys)}, got {len(preds)}"

    n_known = sum(1 for m in keys.values() if m["kind"] == "known")
    n_unk = sum(1 for m in keys.values() if m["kind"] == "unknown")
    fc_ok = dir_ok = unk_rej = vec_ok = same_ms_err = 0
    hard_ok = hard_n = uniq_ok = uniq_n = 0
    tiers = {}
    y_all, s_all = [], []
    y_hard, s_hard, y_easy, s_easy = [], [], [], []
    strict_accepted = strict_correct = 0

    for qc, meta in keys.items():
        pr = preds[qc]
        bc = str(pr["best_choice"]).strip().upper()
        inc = bool(pr["in_catalog"])
        conf = float(pr["match_conf"])
        score = conf if inc else conf * 0.45

        if meta["kind"] == "known":
            gt = meta["gt_letter"]
            pred_id = meta["letter_to_id"].get(bc, "")
            ok_fc = (bc == gt)
            ok_dir = (inc and bc == gt)
            ok_vec = (meta["vec_top1_id"] == meta["true_id"])
            fc_ok += int(ok_fc)
            dir_ok += int(ok_dir)
            vec_ok += int(ok_vec)
            if inc:
                strict_accepted += 1
                strict_correct += int(ok_dir)
            if not ok_fc and pred_id in kits_by_id:
                if kits_by_id[pred_id]["group"] == meta["group"] and meta["group"] != "UNIQUE":
                    same_ms_err += 1
            tiers.setdefault(meta["eval_tier"], []).append(int(ok_fc))
            if meta["is_hard_group"]:
                hard_n += 1
                hard_ok += int(ok_fc)
            else:
                uniq_n += 1
                uniq_ok += int(ok_fc)

            y_all.append(1)
            s_all.append(score)
            y_hard.append(1)
            s_hard.append(score)
            y_easy.append(1)
            s_easy.append(score)
        else:
            unk_rej += int(not inc)
            if inc:
                strict_accepted += 1
            y_all.append(0)
            s_all.append(score)
            if meta.get("difficulty") == "HARD_UNK":
                y_hard.append(0)
                s_hard.append(score)
            else:
                y_easy.append(0)
                s_easy.append(score)

    # Sweep conditional gating threshold (find clean ~45% call rate operating point)
    margins_k = sorted([m["vec_margin"] for m in keys.values() if m["kind"] == "known"])
    thr_45 = margins_k[min(len(margins_k) - 1, int(round(0.45 * len(margins_k))))]
    cond_sweep = []
    for pct, thr in [("35%", margins_k[int(0.35 * len(margins_k))]), ("45%", thr_45), ("55%", margins_k[int(0.55 * len(margins_k))])]:
        c_called = c_ok = c_hard = c_ms_err = 0
        c_tiers = {}
        for qc, meta in keys.items():
            if meta["kind"] != "known":
                continue
            pr = preds[qc]
            bc = str(pr["best_choice"]).strip().upper()
            if meta["vec_margin"] <= thr:
                c_called += 1
                pred_id = meta["letter_to_id"].get(bc, "")
                ok = (bc == meta["gt_letter"])
            else:
                pred_id = meta["vec_top1_id"]
                ok = (pred_id == meta["true_id"])
            c_ok += int(ok)
            c_tiers.setdefault(meta["eval_tier"], []).append(int(ok))
            if meta["is_hard_group"]:
                c_hard += int(ok)
            if not ok and pred_id in kits_by_id and kits_by_id[pred_id]["group"] == meta["group"] and meta["group"] != "UNIQUE":
                c_ms_err += 1
        cr = c_called / n_known
        in_tok = img_tiles * 258 + 290
        cond_sweep.append({
            "target_pct": pct,
            "margin_thr": round(float(thr), 4),
            "call_count": c_called,
            "call_rate_pct": round(cr * 100.0, 1),
            "top1": round(c_ok / n_known * 100.0, 1),
            "hard_group_top1": round(c_hard / max(1, hard_n) * 100.0, 1),
            "same_ms_wrong_grade": c_ms_err,
            "tiers": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(c_tiers.items())},
            "cost_1k_std": cost_1k_jpy(model_tier, in_tok, cr, False),
            "cost_1k_opt": cost_1k_jpy(model_tier, in_tok, cr, True),
        })

    in_tok = img_tiles * 258 + 290
    best_cond = next(c for c in cond_sweep if c["target_pct"] == "45%")
    return {
        "tag": tag,
        "model_tier": model_tier,
        "n_known": n_known,
        "n_unk": n_unk,
        "vec_top1": round(vec_ok / n_known * 100.0, 1),
        "always_top1": round(fc_ok / n_known * 100.0, 1),
        "strict_incat_top1": round(dir_ok / n_known * 100.0, 1),
        "strict_precision": round(strict_correct / max(1, strict_accepted) * 100.0, 1),
        "always_hard_group_top1": round(hard_ok / max(1, hard_n) * 100.0, 1),
        "always_unique_top1": round(uniq_ok / max(1, uniq_n) * 100.0, 1),
        "always_same_ms_wrong_grade": same_ms_err,
        "always_tiers": {k: round(sum(v) / len(v) * 100.0, 1) for k, v in sorted(tiers.items())},
        "cond_45": best_cond,
        "cond_sweep": cond_sweep,
        "unk_rejected": unk_rej,
        "unk_rejected_pct": round(unk_rej / n_unk * 100.0, 1),
        "auroc": round(float(roc_auc_score(y_all, s_all)), 3),
        "hard_unk_auroc": round(float(roc_auc_score(y_hard, s_hard)), 3),
        "easy_unk_auroc": round(float(roc_auc_score(y_easy, s_easy)), 3),
        "in_tokens": in_tok,
        "out_tokens_std": PRICING[model_tier]["out_tok_std"],
        "cost_1k_always_std": cost_1k_jpy(model_tier, in_tok, 1.0, False),
        "cost_1k_always_opt": cost_1k_jpy(model_tier, in_tok, 1.0, True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["parts", "model", "both"], default="both")
    args = ap.parse_args()

    if args.suite in ("parts", "both") and PARTS_KEYS_PATH.exists():
        kraw = json.loads(PARTS_KEYS_PATH.read_text(encoding="utf-8"))
        out = {}
        for tag, kb, tier, tiles in [
            ("flash_aligned5", "aligned_top5", "flash", 2),
            ("pro_aligned5", "aligned_top5", "pro", 2),
            ("flash_aligned8", "aligned_top8", "flash", 4),
        ]:
            res = score_parts_run(tag, kraw[kb], tier, tiles, margin_thr=0.035)
            if res:
                out[tag] = res
                print(
                    f"[PARTS {tag}] Always={res['always_top1']}% | Cond({res['cond_call_rate_pct']}%)={res['cond_top1']}% "
                    f"| UnkRej={res['unk_rejected']}/20 | AUROC={res['auroc']} | Cost(cond)=¥{res['cost_1k_cond_std']}"
                )
        (ROOT / "data" / "parts_bench" / "parts_vlm_opt_scored.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if args.suite in ("model", "both") and MODEL_KEYS_PATH.exists():
        mkeys = json.loads(MODEL_KEYS_PATH.read_text(encoding="utf-8"))
        bd = json.loads((ROOT / "docs" / "data" / "benchmark_data.json").read_text(encoding="utf-8"))
        kits_by_id = {k["id"]: k for k in bd["kits"]}
        out = {}
        for tag, tier in [("flash_mv2_top5", "flash"), ("pro_mv2_top5", "pro")]:
            res = score_model_run(tag, mkeys, kits_by_id, tier, img_tiles=3)
            if res:
                out[tag] = res
                c45 = res["cond_45"]
                print(
                    f"[MODEL {tag}] Always={res['always_top1']}% (Hard={res['always_hard_group_top1']}%, MSerr={res['always_same_ms_wrong_grade']}) "
                    f"| Cond45={c45['top1']}% (Hard={c45['hard_group_top1']}%, MSerr={c45['same_ms_wrong_grade']}) "
                    f"| UnkRej={res['unk_rejected']}/20 | AUROC={res['auroc']}"
                )
        (ROOT / "data" / "model_opt" / "model_vlm_opt_scored.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
