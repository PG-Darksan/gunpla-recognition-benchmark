#!/usr/bin/env python3
"""Phase 5B: Score zero-leak blind domain-specialized VLM re-ranking predictions
against isolated secret_keys/, computing Top-1, In-Candidate Accuracy, Conditional/Adaptive Hybrid,
Tier/Category breakdowns, and exact McNemar p-values vs retrieval baseline & legacy VLM.
"""
import json
from pathlib import Path
from scipy.stats import binomtest

VLM_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/vlm_blind"
)
RES_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/results"
)


def mcnemar_p(base_ok, new_ok):
    fixes = sum(1 for b, n in zip(base_ok, new_ok) if (not b) and n)
    breaks = sum(1 for b, n in zip(base_ok, new_ok) if b and (not n))
    tot = fixes + breaks
    if tot == 0:
        return fixes, breaks, 1.0
    p = float(binomtest(min(fixes, breaks), tot, 0.5, alternative="two-sided").pvalue)
    return fixes, breaks, round(p, 5)


def score_task(task_key: str) -> dict:
    key_path = VLM_ROOT / "secret_keys" / f"{task_key}_keys.json"
    pred_dir = VLM_ROOT / "preds" / task_key
    if not key_path.exists() or not pred_dir.exists():
        return {}
    keys = json.loads(key_path.read_text(encoding="utf-8"))
    preds = {}
    for pf in sorted(pred_dir.glob("*.json")):
        arr = json.loads(pf.read_text(encoding="utf-8"))
        if isinstance(arr, dict):
            arr = arr.get("predictions", arr.get("results", [arr]))
        for r in arr:
            bid = r.get("sheet_id") or r.get("blind_id") or r.get("id")
            if bid:
                preds[bid] = r

    total = len(keys)
    answered = 0
    in_cand = 0
    vlm_ok = []
    base_ok = []
    cond_ok = []
    details = []

    tier_stats = {}
    group_stats = {}

    # Compute adaptive margin threshold from retrieval baseline (bottom 55% margin queries -> send to VLM)
    margins = sorted(v["new_margin"] for v in keys.values())
    m_thr = margins[int(len(margins) * 0.65)] if margins else 1.0

    oot_total = 0
    oot_rejected = 0
    claimed_in = 0
    claimed_in_correct = 0

    for bid, info in sorted(keys.items()):
        pr = preds.get(bid, {})
        choice = str(pr.get("choice", "NONE")).strip().upper()
        in_cand_pred = bool(pr.get("in_candidates", choice != "NONE"))
        if bid in preds:
            answered += 1
        gt = info["gt_label"]
        if gt != "NONE":
            in_cand += 1
        else:
            oot_total += 1
            if not in_cand_pred:
                oot_rejected += 1
        is_vlm_hit = (gt != "NONE") and (choice == gt)
        if in_cand_pred:
            claimed_in += 1
            if is_vlm_hit:
                claimed_in_correct += 1
        is_base_hit = info["new_rank"] == 1
        # Conditional hybrid: call VLM if retrieval margin < threshold (or base_rank uncertain)
        call_vlm = info["new_margin"] <= m_thr
        is_cond_hit = is_vlm_hit if (call_vlm and choice != "NONE") else is_base_hit

        vlm_ok.append(is_vlm_hit)
        base_ok.append(is_base_hit)
        cond_ok.append(is_cond_hit)

        t = info["tier"]
        tier_stats.setdefault(t, {"n": 0, "base": 0, "vlm": 0, "cond": 0})
        tier_stats[t]["n"] += 1
        tier_stats[t]["base"] += int(is_base_hit)
        tier_stats[t]["vlm"] += int(is_vlm_hit)
        tier_stats[t]["cond"] += int(is_cond_hit)

        g = info["group"]
        group_stats.setdefault(g, {"n": 0, "base": 0, "vlm": 0, "cond": 0})
        group_stats[g]["n"] += 1
        group_stats[g]["base"] += int(is_base_hit)
        group_stats[g]["vlm"] += int(is_vlm_hit)
        group_stats[g]["cond"] += int(is_cond_hit)

        details.append({
            "blind_id": bid,
            "qid": info["qid"],
            "name": info["name"],
            "tier": t,
            "group": g,
            "gt_label": gt,
            "choice": choice,
            "in_candidates_pred": in_cand_pred,
            "base_hit": is_base_hit,
            "vlm_hit": is_vlm_hit,
            "reason": pr.get("reason", ""),
        })

    fixes, breaks, pval = mcnemar_p(base_ok, vlm_ok)
    cfixes, cbreaks, cpval = mcnemar_p(base_ok, cond_ok)
    vlm_top1 = round(100.0 * sum(vlm_ok) / max(1, total), 1)
    base_top1 = round(100.0 * sum(base_ok) / max(1, total), 1)
    cond_top1 = round(100.0 * sum(cond_ok) / max(1, total), 1)
    in_cand_acc = round(100.0 * sum(vlm_ok) / max(1, in_cand), 1)
    oot_rej_rate = round(100.0 * oot_rejected / max(1, oot_total), 1) if oot_total else 100.0
    sel_prec = round(100.0 * claimed_in_correct / max(1, claimed_in), 1)

    res = {
        "task": task_key,
        "total": total,
        "answered": answered,
        "candidate_recall_pct": round(100.0 * in_cand / max(1, total), 1),
        "base_top1": base_top1,
        "vlm_always_top1": vlm_top1,
        "vlm_in_cand_acc": in_cand_acc,
        "oot_total": oot_total,
        "oot_rejected": oot_rejected,
        "oot_rejection_pct": oot_rej_rate,
        "selective_precision_pct": sel_prec,
        "vlm_fixes": fixes,
        "vlm_breaks": breaks,
        "vlm_mcnemar_p": pval,
        "cond_top1": cond_top1,
        "cond_fixes": cfixes,
        "cond_breaks": cbreaks,
        "cond_mcnemar_p": cpval,
        "tiers": {
            k: {
                "n": v["n"],
                "base_top1": round(100.0 * v["base"] / v["n"], 1),
                "vlm_top1": round(100.0 * v["vlm"] / v["n"], 1),
                "cond_top1": round(100.0 * v["cond"] / v["n"], 1),
            }
            for k, v in sorted(tier_stats.items())
        },
        "groups": {
            k: {
                "n": v["n"],
                "base_top1": round(100.0 * v["base"] / v["n"], 1),
                "vlm_top1": round(100.0 * v["vlm"] / v["n"], 1),
            }
            for k, v in sorted(group_stats.items())
        },
        "details": details,
    }
    print(
        f"[VLM SCORE] {task_key:18s}: answered={answered}/{total} | candRecall={res['candidate_recall_pct']:5.1f}% | "
        f"Base={base_top1:5.1f}% -> VLM={vlm_top1:5.1f}% (inCand={in_cand_acc:5.1f}%, +{fixes}/-{breaks}, p={pval}) | "
        f"OOT-Rej={oot_rejected}/{oot_total} ({oot_rej_rate:5.1f}%) SelPrec={sel_prec:5.1f}% | Cond={cond_top1:5.1f}%"
    )
    return res


def main():
    out = {}
    for t in ["smartphone_model", "display_model", "smartphone_parts", "display_parts"]:
        r = score_task(t)
        if r:
            out[t] = r
    p = RES_ROOT / "track3_vlm_domain_results.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved VLM blind scores to {p}")


if __name__ == "__main__":
    main()
