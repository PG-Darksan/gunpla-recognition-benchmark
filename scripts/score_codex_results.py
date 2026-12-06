#!/usr/bin/env python3
"""
Standalone Zero-Dependency Scorer & Report Integrator for External Codex / GPT Evaluations.

Evaluates blind predictions generated from the exact same contact sheets used by the
9-model benchmark (Suite A: Model-ID 120 sheets, Suite B: Parts-ID 100 sheets),
computing Always-On, Low-Margin Adaptive, Grade-Protected Suit-Switch, 2D Open-Set,
AUROC, Exact McNemar p-values, and official API cost estimates.

Usage (Standalone scoring inside extracted Pack B):
  python3 score_codex_results.py \
    --model-key codex-gpt-5.3 \
    --display-name "GPT-5.3 Codex" \
    --api-id gpt-5.3-codex \
    --vendor OpenAI \
    --in-usd 1.75 --out-usd 14.0 \
    --model-preds ./codex_results/model_id \
    --parts-preds ./codex_results/parts_id \
    --keys-dir ./secret_keys

Usage (Score AND merge directly into gunpla-recognition-benchmark repo):
  python3 score_codex_results.py ... --merge-repo /path/to/gunpla-recognition-benchmark
"""
import argparse
import json
import math
from pathlib import Path

USD_TO_JPY = 150.0


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)), 4)


def compute_roc_auroc(labels: list[int], scores: list[float]) -> dict:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return {"auroc": 0.5, "best_thr": 0.5, "tpr_at_best": 0.0, "tnr_at_best": 0.0, "roc": []}
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    thresholds = sorted(set(scores), reverse=True)
    pts = [(0.0, 0.0, thresholds[0] + 0.01)]
    tp = fp = i = 0
    while i < len(paired):
        thr = paired[i][0]
        while i < len(paired) and paired[i][0] == thr:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / n_neg, tp / n_pos, thr))
    if pts[-1][0] < 1.0 or pts[-1][1] < 1.0:
        pts.append((1.0, 1.0, 0.0))
    auc = sum((b[0] - a[0]) * (a[1] + b[1]) / 2.0 for a, b in zip(pts, pts[1:]))
    best = max(pts, key=lambda x: x[1] - x[0])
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
    inc = bool(pred.get("in_catalog", True))
    c = max(0.0, min(1.0, float(pred.get("confidence", 0.5))))
    return round(c if inc else c * 0.45, 4)


def load_batch_preds(pred_dir: Path, model_key: str) -> tuple[dict, float | None, list[Path]]:
    preds = {}
    times = []
    files = []
    for b in range(1, 5):
        candidates = [
            pred_dir / f"{model_key}_b{b}.json",
            pred_dir / f"batch_{b}_answers.json",
            pred_dir / f"b{b}.json",
        ]
        fp = next((c for c in candidates if c.exists()), None)
        if fp is None:
            continue
        files.append(fp)
        obj = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "answers" in obj:
            preds.update(obj["answers"])
            if obj.get("elapsed_sec"):
                times.append(float(obj["elapsed_sec"]))
        elif isinstance(obj, dict):
            preds.update(obj)
    total_sec = sum(times) if len(times) == 4 else None
    return preds, total_sec, files


def calc_cost(in_tok: int, out_tok: int, in_usd: float, out_usd: float, rate: float = 1.0) -> tuple[float, float]:
    usd_1k = ((in_tok * in_usd + out_tok * out_usd) / 1_000_000.0) * 1000.0 * rate
    return round(usd_1k, 2), round(usd_1k * USD_TO_JPY, 1)


def score_model_id(preds: dict, keys: dict, meta: dict, total_sec: float | None) -> dict:
    known_qids = [q for q, k in keys.items() if k["kind"] == "known"]
    unk_qids = [q for q, k in keys.items() if k["kind"] == "unknown"]
    group_by_id = {k["true_id"]: k["group"] for k in keys.values() if k["kind"] == "known"}

    def best_id(k, p):
        b = str(p.get("best", "A")).strip().upper()
        return k["letter_map"].get(b, k["step7_top1_id"])

    def same_suit(pid, s7):
        g1 = group_by_id.get(pid, "UNIQUE")
        g2 = group_by_id.get(s7, "UNIQUE")
        return (g1 == g2 and g1 != "UNIQUE") or (pid == s7)

    def eval_rule(fn):
        hit = hard_hit = hard_tot = uniq_hit = uniq_tot = same_ms_err = fixes = breaks = 0
        tiers = {}
        for q in known_qids:
            k, p = keys[q], preds[q]
            pid = fn(k, p)
            ok = pid == k["true_id"]
            base_ok = k["step7_top1_id"] == k["true_id"]
            hit += int(ok)
            fixes += int(ok and not base_ok)
            breaks += int(base_ok and not ok)
            tiers.setdefault(k["eval_tier"], []).append(int(ok))
            if k["is_hard_group"]:
                hard_tot += 1
                hard_hit += int(ok)
                if not ok and group_by_id.get(pid) == k["group"]:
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

    always = eval_rule(best_id)
    cond35 = eval_rule(lambda k, p: best_id(k, p) if k["step7_margin"] < 0.035 else k["step7_top1_id"])
    cond15_dir = eval_rule(lambda k, p: best_id(k, p) if k["step7_margin"] < 0.015 else k["step7_top1_id"])
    cond15_suit = eval_rule(
        lambda k, p: (k["step7_top1_id"] if same_suit(best_id(k, p), k["step7_top1_id"]) else best_id(k, p))
        if k["step7_margin"] < 0.015 else k["step7_top1_id"]
    )
    suit_all = eval_rule(lambda k, p: k["step7_top1_id"] if same_suit(best_id(k, p), k["step7_top1_id"]) else best_id(k, p))
    hyb_conf90 = eval_rule(lambda k, p: best_id(k, p) if (bool(p.get("in_catalog", True)) and float(p.get("confidence", 0)) >= 0.90) else k["step7_top1_id"])
    call_rate = sum(1 for q in known_qids if keys[q]["step7_margin"] < 0.035) / len(known_qids)

    hi_ok = hi_tot = strict_acc = strict_ok = unk_rej = 0
    k_scores, u_scores, u_hard, u_easy = [], [], [], []
    for q in known_qids:
        k, p = keys[q], preds[q]
        ok = best_id(k, p) == k["true_id"]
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
        (u_hard if k.get("difficulty") == "HARD_UNK" else u_easy).append(sc)

    roc_all = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_scores), k_scores + u_scores)
    roc_hard = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_hard), k_scores + u_hard)
    roc_easy = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_easy), k_scores + u_easy)

    u_all, j_all = calc_cost(meta["model_in_tok"], meta["out_tok_std"], meta["in_usd"], meta["out_usd"], 1.0)
    u_all_o, j_all_o = calc_cost(meta["model_in_tok"], meta["out_tok_opt"], meta["in_usd"], meta["out_usd"], 1.0)
    u_c, j_c = calc_cost(meta["model_in_tok"], meta["out_tok_std"], meta["in_usd"], meta["out_usd"], call_rate)
    u_co, j_co = calc_cost(meta["model_in_tok"], meta["out_tok_opt"], meta["in_usd"], meta["out_usd"], call_rate)

    return {
        "key": meta["key"],
        **meta,
        "n_known": len(known_qids),
        "n_unknown": len(unk_qids),
        "call_rate_pct": round(call_rate * 100.0, 1),
        "always": always,
        "cond_margin": cond35,
        "cond15_dir": cond15_dir,
        "cond15_suit": cond15_suit,
        "suit_switch": suit_all,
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
            "in_tokens": meta["model_in_tok"],
            "out_tokens_std": meta["out_tok_std"],
            "out_tokens_opt": meta["out_tok_opt"],
            "always_usd_1k": u_all,
            "always_jpy_1k": j_all,
            "always_opt_usd_1k": u_all_o,
            "always_opt_jpy_1k": j_all_o,
            "cond_usd_1k": u_c,
            "cond_jpy_1k": j_c,
            "cond_opt_usd_1k": u_co,
            "cond_opt_jpy_1k": j_co,
        },
        "measured_sec_per_query": round(total_sec / len(keys), 2) if total_sec else None,
    }


def score_parts_id(preds: dict, keys: dict, meta: dict, total_sec: float | None) -> dict:
    known_qids = [q for q, k in keys.items() if k["kind"] == "known"]
    unk_qids = [q for q, k in keys.items() if k["kind"] == "unknown"]

    def best_id(k, p):
        b = str(p.get("best", "A")).strip().upper()
        return k["letter_map"].get(b, k["p5_top1_id"])

    def eval_rule(fn):
        hit = fixes = breaks = in_cand_hit = in_cand_tot = 0
        tiers, cats = {}, {}
        for q in known_qids:
            k, p = keys[q], preds[q]
            pid = fn(k, p)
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
    cond35 = eval_rule(lambda k, p: best_id(k, p) if k["p5_margin"] < 0.035 else k["p5_top1_id"])
    cond20 = eval_rule(lambda k, p: best_id(k, p) if k["p5_margin"] < 0.020 else k["p5_top1_id"])
    call_rate = sum(1 for q in known_qids if keys[q]["p5_margin"] < 0.035) / len(known_qids)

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
        (u_hard if k.get("difficulty") == "HARD_UNK" else u_easy).append(sc)

    roc_all = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_scores), k_scores + u_scores)
    roc_hard = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_hard), k_scores + u_hard)
    roc_easy = compute_roc_auroc([1] * len(k_scores) + [0] * len(u_easy), k_scores + u_easy)

    u_all, j_all = calc_cost(meta["parts_in_tok"], meta["out_tok_std"], meta["in_usd"], meta["out_usd"], 1.0)
    u_all_o, j_all_o = calc_cost(meta["parts_in_tok"], meta["out_tok_opt"], meta["in_usd"], meta["out_usd"], 1.0)
    u_c, j_c = calc_cost(meta["parts_in_tok"], meta["out_tok_std"], meta["in_usd"], meta["out_usd"], call_rate)
    u_co, j_co = calc_cost(meta["parts_in_tok"], meta["out_tok_opt"], meta["in_usd"], meta["out_usd"], call_rate)

    return {
        "key": meta["key"],
        **meta,
        "n_known": len(known_qids),
        "n_unknown": len(unk_qids),
        "call_rate_pct": round(call_rate * 100.0, 1),
        "always": always,
        "cond_margin": cond35,
        "cond20": cond20,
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
            "in_tokens": meta["parts_in_tok"],
            "out_tokens_std": meta["out_tok_std"],
            "out_tokens_opt": meta["out_tok_opt"],
            "always_usd_1k": u_all,
            "always_jpy_1k": j_all,
            "always_opt_usd_1k": u_all_o,
            "always_opt_jpy_1k": j_all_o,
            "cond_usd_1k": u_c,
            "cond_jpy_1k": j_c,
            "cond_opt_usd_1k": u_co,
            "cond_opt_jpy_1k": j_co,
        },
        "measured_sec_per_query": round(total_sec / len(keys), 2) if total_sec else None,
    }


def main():
    ap = argparse.ArgumentParser(description="Score external Codex / GPT blind evaluations and optionally merge into benchmark repo.")
    ap.add_argument("--model-key", required=True, help="Unique model key, e.g. gpt-5.3-codex-medium")
    ap.add_argument("--display-name", required=True, help="Display name, e.g. 'GPT-5.3 Codex'")
    ap.add_argument("--api-id", required=True, help="Official API model ID, e.g. gpt-5.3-codex")
    ap.add_argument("--vendor", default="OpenAI")
    ap.add_argument("--family", default="GPT-5 / Codex")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--in-usd", type=float, default=1.75, help="Input price USD / 1M tokens")
    ap.add_argument("--out-usd", type=float, default=14.0, help="Output price USD / 1M tokens")
    ap.add_argument("--cached-usd", type=float, default=0.175, help="Cached input price USD / 1M tokens")
    ap.add_argument("--model-in-tok", type=int, default=1550)
    ap.add_argument("--parts-in-tok", type=int, default=1100)
    ap.add_argument("--out-tok-std", type=int, default=350)
    ap.add_argument("--out-tok-opt", type=int, default=110)
    ap.add_argument("--price-note", default="公式API定価換算（外部PC Codex 実測）")
    ap.add_argument("--keys-dir", type=Path, default=Path("./secret_keys"))
    ap.add_argument("--model-preds", type=Path, default=None, help="Directory with Model-ID batch JSON files")
    ap.add_argument("--parts-preds", type=Path, default=None, help="Directory with Parts-ID batch JSON files")
    ap.add_argument("--out-json", type=Path, default=Path("./codex_scored_summary.json"))
    ap.add_argument("--merge-repo", type=Path, default=None, help="Path to gunpla-recognition-benchmark repo to merge results directly")
    args = ap.parse_args()

    meta = {
        "key": args.model_key,
        "display_name": args.display_name,
        "api_model_id": args.api_id,
        "swarm_model_id": args.model_key,
        "vendor": args.vendor,
        "family": args.family,
        "effort": args.effort,
        "in_usd": args.in_usd,
        "out_usd": args.out_usd,
        "cached_usd": args.cached_usd,
        "model_in_tok": args.model_in_tok,
        "parts_in_tok": args.parts_in_tok,
        "out_tok_std": args.out_tok_std,
        "out_tok_opt": args.out_tok_opt,
        "price_note": args.price_note,
    }

    out = {"model_key": args.model_key, "model_id": None, "parts_id": None}
    m_files, p_files = [], []

    if args.model_preds and args.model_preds.exists():
        m_keys = json.loads((args.keys_dir / "model_id_keys.json").read_text(encoding="utf-8"))
        m_preds, m_sec, m_files = load_batch_preds(args.model_preds, args.model_key)
        if len(m_preds) != len(m_keys):
            raise SystemExit(f"[ERROR] Model-ID predictions incomplete: got {len(m_preds)}/{len(m_keys)}")
        mr = score_model_id(m_preds, m_keys, meta, m_sec)
        out["model_id"] = mr
        print(
            f"[Model-ID] {mr['display_name']} ({mr['api_model_id']}): "
            f"Always={mr['always']['top1']}% | Cond35(40%)={mr['cond_margin']['top1']}% | "
            f"Cond15(26%)={mr['cond15_dir']['top1']}% | Cond15+Suit={mr['cond15_suit']['top1']}% | "
            f"SuitAll={mr['suit_switch']['top1']}% | AUC={mr['open_set']['auroc']:.3f} "
            f"(Unk {mr['open_set']['direct_unk_rejected']}/20) | Cond40 ¥{mr['api_cost']['cond_jpy_1k']}/1k"
        )

    if args.parts_preds and args.parts_preds.exists():
        p_keys = json.loads((args.keys_dir / "parts_id_keys.json").read_text(encoding="utf-8"))
        p_preds, p_sec, p_files = load_batch_preds(args.parts_preds, args.model_key)
        if len(p_preds) != len(p_keys):
            raise SystemExit(f"[ERROR] Parts-ID predictions incomplete: got {len(p_preds)}/{len(p_keys)}")
        pr = score_parts_id(p_preds, p_keys, meta, p_sec)
        out["parts_id"] = pr
        print(
            f"[Parts-ID] {pr['display_name']} ({pr['api_model_id']}): "
            f"Always={pr['always']['top1']}% | Cond20(32.5%)={pr['cond20']['top1']}% | "
            f"Cond35(41.2%)={pr['cond_margin']['top1']}% | InCand={pr['always']['in_cand_acc']}% | "
            f"AUC={pr['open_set']['auroc']:.3f} (Unk {pr['open_set']['direct_unk_rejected']}/20) | "
            f"Cond41 ¥{pr['api_cost']['cond_jpy_1k']}/1k"
        )

    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved scored summary -> {args.out_json}")

    if args.merge_repo:
        repo = args.merge_repo.resolve()
        mm_dir = repo / "experiments" / "multimodel_vlm"
        sum_path = mm_dir / "summary.json"
        summary = json.loads(sum_path.read_text(encoding="utf-8"))

        if out["model_id"]:
            raw_dst = mm_dir / "raw" / "model_id"
            raw_dst.mkdir(parents=True, exist_ok=True)
            for idx, fp in enumerate(m_files, 1):
                (raw_dst / f"{args.model_key}_b{idx}.json").write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
            rows = [r for r in summary["model_id_rows"] if r["key"] != args.model_key]
            rows.append(out["model_id"])
            summary["model_id_rows"] = rows

        if out["parts_id"]:
            raw_dst = mm_dir / "raw" / "parts_id"
            raw_dst.mkdir(parents=True, exist_ok=True)
            for idx, fp in enumerate(p_files, 1):
                (raw_dst / f"{args.model_key}_b{idx}.json").write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
            rows = [r for r in summary["parts_id_rows"] if r["key"] != args.model_key]
            rows.append(out["parts_id"])
            summary["parts_id_rows"] = rows

        summary["total_models"] = len(summary["model_id_rows"])
        summary["total_evals"] = sum(r["n_known"] + r["n_unknown"] for r in summary["model_id_rows"]) + sum(
            r["n_known"] + r["n_unknown"] for r in summary["parts_id_rows"]
        )
        sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Merged into {sum_path} (total_models={summary['total_models']}, total_evals={summary['total_evals']})")
        print("Next step: run merge_multimodel_vlm.py -> compute_adaptive_analysis.py -> build_standalone_html.py -> build_encrypted_site.py")


if __name__ == "__main__":
    main()
