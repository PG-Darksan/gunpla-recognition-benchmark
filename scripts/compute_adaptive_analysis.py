#!/usr/bin/env python3
"""
Compute comprehensive Step 7 / P-Step 5 + LLM Adaptive Hybrid analysis across all 9
exact-ID models (1,980 blind evals) + Claude 5.5 13-config suite (1,300 evals), and
merge the structured results into docs/data/benchmark_data.json["adaptive_hybrid"].

Covers:
  - Margin threshold sweeps (call rate 0% -> 100%) for Model-ID (direct & grade-protected
    suit-switch) and Parts-ID
  - 2D Open-Set Adaptive Gate (low margin OR low top-1 score) capturing 95-100% of
    unknowns while slashing known false rejections (K-FP) & API cost
  - 2-Stage VLM Cascades (Step 7 -> Fast VLM -> Strong VLM only on disagreement / low conf)
  - 5-Fold Out-of-Fold CV robustness check & Exact McNemar p-values
  - Official Dec-2026 & Jan-2027 API cost estimates (Standard & Low-Thinking) + expected GPU latency
  - Side-by-side comparison with legacy adaptive studies (91.0% adaptive contour / 91.2% P-Opt 6)

Zero external pip dependencies beyond Pillow (for deterministic Parts-ID sheet reconstruction).
"""
import json
import math
import random
import string
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS = REPO_ROOT / "docs" / "assets"
BENCH_JSON = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
MM_DIR = REPO_ROOT / "experiments" / "multimodel_vlm"
CR_DIR = REPO_ROOT / "experiments" / "claude_rerank" / "results"

USD_TO_JPY = 150.0
MODEL_ORDER = [
    "gemini-4-carbon-medium",
    "gemini-4-neon-medium",
    "gemini-4-hydrogen-medium",
    "gemini-3.8-flash-tiered",
    "claude-sonnet-5-5-medium",
    "claude-opus-5-5-medium",
    "gemini-3-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)), 4)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    paired = sorted(zip(scores, labels), key=lambda x: -x[0])
    pts = [(0.0, 0.0)]
    tp = fp = i = 0
    while i < len(paired):
        thr = paired[i][0]
        while i < len(paired) and paired[i][0] == thr:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / n_neg, tp / n_pos))
    return round(sum((b[0] - a[0]) * (a[1] + b[1]) / 2.0 for a, b in zip(pts, pts[1:])), 4)


def vlm_open_score(p: dict) -> float:
    inc = bool(p.get("in_catalog", True))
    c = max(0.0, min(1.0, float(p.get("confidence", 0.5))))
    return round(c if inc else c * 0.45, 4)


def calc_jpy(meta: dict, suite: str, rate: float, opt: bool = False, y2027: bool = False) -> float:
    in_tok = meta["model_in_tok"] if suite == "model" else meta["parts_in_tok"]
    out_tok = meta["out_tok_opt"] if opt else meta["out_tok_std"]
    in_r = meta.get("in_usd_2027", meta["in_usd"]) if y2027 else meta["in_usd"]
    out_r = meta.get("out_usd_2027", meta["out_usd"]) if y2027 else meta["out_usd"]
    return round(((in_tok * in_r + out_tok * out_r) / 1_000_000.0) * 1000.0 * rate * USD_TO_JPY, 1)


def reconstruct_model_keys(bench: dict) -> dict:
    kits = bench["kits"]
    kit_by_id = {k["id"]: k for k in kits}
    group_of = {k["id"]: k["group"] for k in kits}
    items = []
    for k in kits:
        top3 = [c["id"] for c in k["af_top3"]]
        cands = list(top3)
        g = group_of[cands[0]]
        if g != "UNIQUE":
            cands += [kid for kid in sorted(group_of) if group_of[kid] == g and kid not in cands]
        items.append({
            "kind": "known",
            "true_id": k["id"],
            "name": k["name"],
            "grade": k["grade"],
            "group": k["group"],
            "is_hard_group": k["is_hard_group"],
            "eval_tier": k["eval_tier"],
            "step7_top1_id": top3[0],
            "step7_top1_score": round(float(k["af_top3"][0]["score"]), 4),
            "step7_margin": round(k["af_top3"][0]["score"] - k["af_top3"][1]["score"], 4),
            "candidates_raw": cands,
        })
    for u in bench["unknowns"]:
        c0 = u["closest_cat_id"]
        cands = [c0]
        g = group_of[c0]
        if g != "UNIQUE":
            cands += [kid for kid in sorted(group_of) if group_of[kid] == g and kid not in cands]
        base_k = kit_by_id[c0]
        for cand_k in kits:
            if len(cands) >= 4:
                break
            if cand_k["id"] not in cands and (cand_k["series"] == base_k["series"] or cand_k["grade"] == base_k["grade"]):
                cands.append(cand_k["id"])
        items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "name": u["name"],
            "difficulty": u["difficulty"],
            "step7_top1_id": c0,
            "step7_top1_score": round(float(u["top1_score"]), 4),
            "step7_margin": round(float(u["margin"]), 4),
            "candidates_raw": cands,
        })
    rng = random.Random(20261206)
    rng.shuffle(items)
    keys = {}
    for idx, it in enumerate(items):
        qid = f"M{idx + 1:03d}"
        cs = list(it["candidates_raw"])
        rng.shuffle(cs)
        lm = dict(zip(string.ascii_uppercase[: len(cs)], cs))
        keys[qid] = {
            **it,
            "letter_map": lm,
            "gt_letter": next((L for L, kid in lm.items() if kid == it["true_id"]), None),
        }
    return keys


def part_visual_vec(path: Path, rot: int = 0) -> list[float]:
    im = Image.open(path).convert("RGB").rotate(rot).resize((24, 24), Image.BILINEAR)
    px = list(im.get_flattened_data()) if hasattr(im, "get_flattened_data") else list(im.getdata())
    v = []
    for r, g, b in px:
        if r > 238 and g > 238 and b > 238:
            v.extend([0.0, 0.0, 0.0])
        else:
            v.extend([r / 255.0 - 0.5, g / 255.0 - 0.5, b / 255.0 - 0.5])
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def reconstruct_parts_keys(bench: dict) -> dict:
    pb = bench["parts_benchmark"]
    parts, unknowns = pb["parts"], pb["unknowns"]
    cat_vecs = {
        p["id"]: [part_visual_vec(ASSETS / "parts" / "runner" / f"{p['id']}.jpg", r) for r in (0, 90, 180, 270)]
        for p in parts
    }

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def fill_to_5(seed_ids, q_path):
        qv = part_visual_vec(q_path, 0)
        cands = list(seed_ids)
        scored = sorted(
            ((max(dot(qv, rv) for rv in cat_vecs[cp["id"]]), cp["id"]) for cp in parts if cp["id"] not in cands),
            reverse=True,
        )
        for _, cid in scored:
            if len(cands) >= 5:
                break
            cands.append(cid)
        return cands[:5]

    items = []
    for p in parts:
        qp = ASSETS / "parts" / "query" / f"{p['id']}.jpg"
        top3 = [c["id"] for c in p["p5_top3"]]
        items.append({
            "kind": "known",
            "true_id": p["id"],
            "p5_top1_id": top3[0],
            "p5_top1_score": round(float(p["p5_top3"][0]["score"]), 4),
            "p5_margin": round(float(p["p5_margin"]), 4),
            "candidates_raw": fill_to_5(top3, qp),
            "primary_tier": p["primary_tier"],
            "category": p["category"],
        })
    for u in unknowns:
        qp = ASSETS / "parts" / "unknown" / f"{u['id']}.jpg"
        c0 = u["closest_part_id"]
        items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "p5_top1_id": c0,
            "p5_top1_score": round(float(u["top1_score"]), 4),
            "p5_margin": round(float(u["margin"]), 4),
            "candidates_raw": fill_to_5([c0], qp),
            "difficulty": u["difficulty"],
        })
    rng = random.Random(20261207)
    rng.shuffle(items)
    keys = {}
    for idx, it in enumerate(items):
        qid = f"P{idx + 1:03d}"
        cs = list(it["candidates_raw"])
        rng.shuffle(cs)
        lm = dict(zip(["A", "B", "C", "D", "E"], cs))
        keys[qid] = {
            **it,
            "letter_map": lm,
            "gt_letter": next((L for L, pid in lm.items() if pid == it["true_id"]), None),
        }
    return keys


def main() -> None:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    summary = json.loads((MM_DIR / "summary.json").read_text(encoding="utf-8"))
    kits = bench["kits"]
    kit_by_id = {k["id"]: k for k in kits}

    def same_suit(pid: str, s7: str) -> bool:
        g1 = kit_by_id[pid]["group"] if pid in kit_by_id else "UNIQUE"
        g2 = kit_by_id[s7]["group"] if s7 in kit_by_id else "UNIQUE"
        return (g1 == g2 and g1 != "UNIQUE") or (pid == s7)

    m_keys = reconstruct_model_keys(bench)
    p_keys = reconstruct_parts_keys(bench)
    known_m = [q for q, k in m_keys.items() if k["kind"] == "known"]
    unk_m = [q for q, k in m_keys.items() if k["kind"] == "unknown"]
    known_p = [q for q, k in p_keys.items() if k["kind"] == "known"]
    unk_p = [q for q, k in p_keys.items() if k["kind"] == "unknown"]

    m_meta = {r["key"]: r for r in summary["model_id_rows"]}
    p_meta = {r["key"]: r for r in summary["parts_id_rows"]}

    # Support any newly added model keys (e.g., future Codex / GPT runs) appended after MODEL_ORDER
    ordered_keys = [k for k in MODEL_ORDER if k in m_meta] + [k for k in m_meta if k not in MODEL_ORDER]

    m_preds, p_preds = {}, {}
    for mk in ordered_keys:
        mp, pp = {}, {}
        for b in range(1, 5):
            mf = MM_DIR / "raw" / "model_id" / f"{mk}_b{b}.json"
            if mf.exists():
                mp.update(json.loads(mf.read_text(encoding="utf-8"))["answers"])
            pf = MM_DIR / "raw" / "parts_id" / f"{mk}_b{b}.json"
            if pf.exists():
                pp.update(json.loads(pf.read_text(encoding="utf-8"))["answers"])
        if len(mp) == len(m_keys):
            m_preds[mk] = mp
        if len(pp) == len(p_keys):
            p_preds[mk] = pp

    def best_m(k, p):
        return k["letter_map"].get(str(p.get("best", "A")).strip().upper(), k["step7_top1_id"])

    def best_p(k, p):
        return k["letter_map"].get(str(p.get("best", "A")).strip().upper(), k["p5_top1_id"])

    def eval_m(mk: str, gate_fn, rule: str = "direct") -> dict:
        preds, meta = m_preds[mk], m_meta[mk]
        k_call = u_call = hit = fix = brk = hard_hit = hard_tot = same_err = unk_rej = k_fp = 0
        k_sc, u_sc = [], []
        tiers = {}
        for q in known_m:
            k, p = m_keys[q], preds[q]
            base_ok = k["step7_top1_id"] == k["true_id"]
            if gate_fn(k):
                k_call += 1
                v = best_m(k, p)
                if rule == "direct":
                    pid = v
                elif rule == "suit_switch":
                    pid = k["step7_top1_id"] if same_suit(v, k["step7_top1_id"]) else v
                elif rule == "hybrid_conf90":
                    pid = v if (not same_suit(v, k["step7_top1_id"]) or float(p.get("confidence", 0)) >= 0.90) else k["step7_top1_id"]
                else:
                    pid = v
                k_sc.append(vlm_open_score(p))
                if not bool(p.get("in_catalog", True)):
                    k_fp += 1
            else:
                pid = k["step7_top1_id"]
                k_sc.append(0.95 + 0.04 * min(1.0, k["step7_top1_score"]))
            ok = pid == k["true_id"]
            hit += int(ok)
            fix += int(ok and not base_ok)
            brk += int(base_ok and not ok)
            tiers.setdefault(k["eval_tier"], []).append(int(ok))
            if k["is_hard_group"]:
                hard_tot += 1
                hard_hit += int(ok)
                if not ok and pid in kit_by_id and kit_by_id[pid]["group"] == k["group"]:
                    same_err += 1
        for q in unk_m:
            k, p = m_keys[q], preds[q]
            if gate_fn(k):
                u_call += 1
                u_sc.append(vlm_open_score(p))
                if not bool(p.get("in_catalog", True)):
                    unk_rej += 1
            else:
                u_sc.append(0.95 + 0.04 * min(1.0, k["step7_top1_score"]))
        cr = k_call / len(known_m)
        vsec = meta.get("measured_sec_per_query") or 0.0
        return {
            "call_pct": round(cr * 100.0, 1),
            "unk_cap": u_call,
            "top1": round(hit / len(known_m) * 100.0, 1),
            "fix": fix,
            "brk": brk,
            "mcnemar_p": mcnemar_exact(brk, fix),
            "hard": round(hard_hit / max(1, hard_tot) * 100.0, 1),
            "same_ms": same_err,
            "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
            "auroc": compute_auroc([1] * len(known_m) + [0] * len(unk_m), k_sc + u_sc),
            "unk_rej": unk_rej,
            "k_fp": k_fp,
            "jpy_std": calc_jpy(meta, "model", cr, False, False),
            "jpy_opt": calc_jpy(meta, "model", cr, True, False),
            "jpy_2027": calc_jpy(meta, "model", cr, False, True),
            "jpy_opt_2027": calc_jpy(meta, "model", cr, True, True),
            "sec_gpu": round(0.09 + cr * vsec, 2),
        }

    def eval_p(mk: str, gate_fn) -> dict:
        preds, meta = p_preds[mk], p_meta[mk]
        k_call = u_call = hit = fix = brk = unk_rej = k_fp = 0
        k_sc, u_sc = [], []
        for q in known_p:
            k, p = p_keys[q], preds[q]
            base_ok = k["p5_top1_id"] == k["true_id"]
            if gate_fn(k):
                k_call += 1
                pid = best_p(k, p)
                k_sc.append(vlm_open_score(p))
                if not bool(p.get("in_catalog", True)):
                    k_fp += 1
            else:
                pid = k["p5_top1_id"]
                k_sc.append(0.95 + 0.04 * min(1.0, k["p5_top1_score"]))
            ok = pid == k["true_id"]
            hit += int(ok)
            fix += int(ok and not base_ok)
            brk += int(base_ok and not ok)
        for q in unk_p:
            k, p = p_keys[q], preds[q]
            if gate_fn(k):
                u_call += 1
                u_sc.append(vlm_open_score(p))
                if not bool(p.get("in_catalog", True)):
                    unk_rej += 1
            else:
                u_sc.append(0.95 + 0.04 * min(1.0, k["p5_top1_score"]))
        cr = k_call / len(known_p)
        vsec = meta.get("measured_sec_per_query") or 0.0
        return {
            "call_pct": round(cr * 100.0, 1),
            "unk_cap": u_call,
            "top1": round(hit / len(known_p) * 100.0, 1),
            "fix": fix,
            "brk": brk,
            "mcnemar_p": mcnemar_exact(brk, fix),
            "auroc": compute_auroc([1] * len(known_p) + [0] * len(unk_p), k_sc + u_sc),
            "unk_rej": unk_rej,
            "k_fp": k_fp,
            "jpy_std": calc_jpy(meta, "parts", cr, False, False),
            "jpy_opt": calc_jpy(meta, "parts", cr, True, False),
            "jpy_2027": calc_jpy(meta, "parts", cr, False, True),
            "jpy_opt_2027": calc_jpy(meta, "parts", cr, True, True),
            "sec_gpu": round(0.08 + cr * vsec, 2),
        }

    # 5-Fold OOF CV for threshold robustness on Model-ID
    fold_ids = list(known_m)
    random.Random(42).shuffle(fold_ids)
    folds = [fold_ids[i::5] for i in range(5)]
    cv_thrs = [0.010, 0.0125, 0.015, 0.020, 0.025, 0.030, 0.035, 0.045]

    def calc_oof(mk: str, mode: str) -> float:
        preds = m_preds[mk]
        hits = 0
        for fi in range(5):
            test_q = folds[fi]
            train_q = [q for j in range(5) if j != fi for q in folds[j]]
            best_t, best_sc = 0.015, -1
            for t in cv_thrs:
                h = 0
                for q in train_q:
                    k = m_keys[q]
                    if k["step7_margin"] < t:
                        v = best_m(k, preds[q])
                        ch = (k["step7_top1_id"] if same_suit(v, k["step7_top1_id"]) else v) if mode == "suit_switch" else v
                    else:
                        ch = k["step7_top1_id"]
                    h += int(ch == k["true_id"])
                if h > best_sc:
                    best_sc, best_t = h, t
            for q in test_q:
                k = m_keys[q]
                if k["step7_margin"] < best_t:
                    v = best_m(k, preds[q])
                    ch = (k["step7_top1_id"] if same_suit(v, k["step7_top1_id"]) else v) if mode == "suit_switch" else v
                else:
                    ch = k["step7_top1_id"]
                hits += int(ch == k["true_id"])
        return round(hits / len(known_m) * 100.0, 1)

    m_thrs = [0.0, 0.010, 0.0125, 0.015, 0.020, 0.025, 0.030, 0.035, 0.050, 1.0]
    p_thrs = [0.0, 0.015, 0.020, 0.025, 0.030, 0.035, 0.045, 0.060, 1.0]

    model_rows = []
    for mk in ordered_keys:
        if mk not in m_preds:
            continue
        meta = m_meta[mk]
        model_rows.append({
            "key": mk,
            "display_name": meta["display_name"],
            "api_model_id": meta["api_model_id"],
            "vendor": meta["vendor"],
            "in_usd": meta["in_usd"],
            "out_usd": meta["out_usd"],
            "in_usd_2027": meta.get("in_usd_2027", meta["in_usd"]),
            "out_usd_2027": meta.get("out_usd_2027", meta["out_usd"]),
            "measured_sec": meta.get("measured_sec_per_query"),
            "always": eval_m(mk, lambda k: True, "direct"),
            "m125_dir": eval_m(mk, lambda k: k["step7_margin"] < 0.0125, "direct"),
            "m15_dir": eval_m(mk, lambda k: k["step7_margin"] < 0.015, "direct"),
            "m15_suit": eval_m(mk, lambda k: k["step7_margin"] < 0.015, "suit_switch"),
            "m35_dir": eval_m(mk, lambda k: k["step7_margin"] < 0.035, "direct"),
            "m35_hyb": eval_m(mk, lambda k: k["step7_margin"] < 0.035, "hybrid_conf90"),
            "open2d_suit": eval_m(mk, lambda k: k["step7_margin"] < 0.025 or k["step7_top1_score"] < 0.91, "suit_switch"),
            "oof_dir": calc_oof(mk, "direct"),
            "oof_suit": calc_oof(mk, "suit_switch"),
            "sweep_dir": [eval_m(mk, lambda k, t=t: (k["step7_margin"] < t) if t < 1.0 else True, "direct") for t in m_thrs],
            "sweep_suit": [eval_m(mk, lambda k, t=t: (k["step7_margin"] < t) if t < 1.0 else True, "suit_switch") for t in m_thrs],
        })

    parts_rows = []
    for mk in ordered_keys:
        if mk not in p_preds:
            continue
        meta = p_meta[mk]
        parts_rows.append({
            "key": mk,
            "display_name": meta["display_name"],
            "api_model_id": meta["api_model_id"],
            "vendor": meta["vendor"],
            "measured_sec": meta.get("measured_sec_per_query"),
            "always": eval_p(mk, lambda k: True),
            "m20": eval_p(mk, lambda k: k["p5_margin"] < 0.020),
            "m35": eval_p(mk, lambda k: k["p5_margin"] < 0.035),
            "open2d": eval_p(mk, lambda k: k["p5_margin"] < 0.035 or k["p5_top1_score"] < 0.85),
            "sweep": [eval_p(mk, lambda k, t=t: (k["p5_margin"] < t) if t < 1.0 else True) for t in p_thrs],
        })

    # 2-Stage VLM Cascades (Model-ID & Parts-ID)
    cascades_model = []
    for g_label, g_fn in [
        ("閉集合ゲート (m<0.020・30%)", lambda k: k["step7_margin"] < 0.020),
        ("オープンセット2Dゲート (m<0.025|s<0.91・56%)", lambda k: k["step7_margin"] < 0.025 or k["step7_top1_score"] < 0.91),
    ]:
        for fast_k, strong_k, rule, rule_lbl in [
            ("gemini-3.8-flash-tiered", "gemini-4-neon-medium", "suit_switch", "グレード保護"),
            ("gemini-3.8-flash-tiered", "gemini-4-carbon-medium", "direct", "直接採用"),
            ("gemini-4-hydrogen-medium", "gemini-4-neon-medium", "suit_switch", "グレード保護"),
            ("gemini-4-hydrogen-medium", "gemini-4-carbon-medium", "direct", "直接採用"),
        ]:
            if fast_k not in m_preds or strong_k not in m_preds:
                continue
            s1 = s2 = hit = fix = brk = unk_rej = k_fp = 0
            k_sc, u_sc = [], []
            for q in known_m:
                k = m_keys[q]
                base_ok = k["step7_top1_id"] == k["true_id"]
                if not g_fn(k):
                    pid = k["step7_top1_id"]
                    k_sc.append(0.95 + 0.04 * min(1.0, k["step7_top1_score"]))
                else:
                    s1 += 1
                    p1 = m_preds[fast_k][q]
                    esc = (best_m(k, p1) != k["step7_top1_id"]) or (not bool(p1.get("in_catalog", True))) or (float(p1.get("confidence", 0)) < 0.85)
                    if esc:
                        s2 += 1
                        pu = m_preds[strong_k][q]
                    else:
                        pu = p1
                    v = best_m(k, pu)
                    pid = (k["step7_top1_id"] if same_suit(v, k["step7_top1_id"]) else v) if rule == "suit_switch" else v
                    k_sc.append(vlm_open_score(pu))
                    if not bool(pu.get("in_catalog", True)):
                        k_fp += 1
                ok = pid == k["true_id"]
                hit += int(ok)
                fix += int(ok and not base_ok)
                brk += int(base_ok and not ok)
            for q in unk_m:
                k = m_keys[q]
                if not g_fn(k):
                    u_sc.append(0.95 + 0.04 * min(1.0, k["step7_top1_score"]))
                else:
                    p1 = m_preds[fast_k][q]
                    esc = (best_m(k, p1) != k["step7_top1_id"]) or (not bool(p1.get("in_catalog", True))) or (float(p1.get("confidence", 0)) < 0.85)
                    pu = m_preds[strong_k][q] if esc else p1
                    u_sc.append(vlm_open_score(pu))
                    if not bool(pu.get("in_catalog", True)):
                        unk_rej += 1
            r1, r2 = s1 / len(known_m), s2 / len(known_m)
            cascades_model.append({
                "gate": g_label,
                "route": f"Step 7 → {m_meta[fast_k]['display_name']} → {m_meta[strong_k]['display_name']}",
                "rule": rule_lbl,
                "s1_pct": round(r1 * 100.0, 1),
                "s2_pct": round(r2 * 100.0, 1),
                "top1": round(hit / len(known_m) * 100.0, 1),
                "fix": fix,
                "brk": brk,
                "mcnemar_p": mcnemar_exact(brk, fix),
                "auroc": compute_auroc([1] * len(known_m) + [0] * len(unk_m), k_sc + u_sc),
                "unk_rej": unk_rej,
                "k_fp": k_fp,
                "jpy_std": round(calc_jpy(m_meta[fast_k], "model", r1) + calc_jpy(m_meta[strong_k], "model", r2), 1),
                "jpy_opt": round(calc_jpy(m_meta[fast_k], "model", r1, True) + calc_jpy(m_meta[strong_k], "model", r2, True), 1),
                "jpy_2027": round(calc_jpy(m_meta[fast_k], "model", r1, False, True) + calc_jpy(m_meta[strong_k], "model", r2, False, True), 1),
                "sec_gpu": round(0.09 + r1 * (m_meta[fast_k].get("measured_sec_per_query") or 0) + r2 * (m_meta[strong_k].get("measured_sec_per_query") or 0), 2),
            })

    cascades_parts = []
    for g_label, g_fn in [
        ("閉集合ゲート (m<0.020・32.5%)", lambda k: k["p5_margin"] < 0.020),
        ("バランスゲート (m<0.035・41.2%)", lambda k: k["p5_margin"] < 0.035),
    ]:
        for fast_k, strong_k in [
            ("gemini-3.8-flash-tiered", "gemini-4-neon-medium"),
            ("gemini-3.8-flash-tiered", "gemini-4-carbon-medium"),
            ("gemini-4-hydrogen-medium", "gemini-4-neon-medium"),
            ("gemini-4-hydrogen-medium", "gemini-4-carbon-medium"),
        ]:
            if fast_k not in p_preds or strong_k not in p_preds:
                continue
            s1 = s2 = hit = fix = brk = unk_rej = k_fp = 0
            k_sc, u_sc = [], []
            for q in known_p:
                k = p_keys[q]
                base_ok = k["p5_top1_id"] == k["true_id"]
                if not g_fn(k):
                    pid = k["p5_top1_id"]
                    k_sc.append(0.95 + 0.04 * min(1.0, k["p5_top1_score"]))
                else:
                    s1 += 1
                    p1 = p_preds[fast_k][q]
                    esc = (best_p(k, p1) != k["p5_top1_id"]) or (not bool(p1.get("in_catalog", True))) or (float(p1.get("confidence", 0)) < 0.85)
                    if esc:
                        s2 += 1
                        pu = p_preds[strong_k][q]
                    else:
                        pu = p1
                    pid = best_p(k, pu)
                    k_sc.append(vlm_open_score(pu))
                    if not bool(pu.get("in_catalog", True)):
                        k_fp += 1
                ok = pid == k["true_id"]
                hit += int(ok)
                fix += int(ok and not base_ok)
                brk += int(base_ok and not ok)
            for q in unk_p:
                k = p_keys[q]
                if not g_fn(k):
                    u_sc.append(0.95 + 0.04 * min(1.0, k["p5_top1_score"]))
                else:
                    p1 = p_preds[fast_k][q]
                    esc = (best_p(k, p1) != k["p5_top1_id"]) or (not bool(p1.get("in_catalog", True))) or (float(p1.get("confidence", 0)) < 0.85)
                    pu = p_preds[strong_k][q] if esc else p1
                    u_sc.append(vlm_open_score(pu))
                    if not bool(pu.get("in_catalog", True)):
                        unk_rej += 1
            r1, r2 = s1 / len(known_p), s2 / len(known_p)
            cascades_parts.append({
                "gate": g_label,
                "route": f"P-Step 5 → {p_meta[fast_k]['display_name']} → {p_meta[strong_k]['display_name']}",
                "s1_pct": round(r1 * 100.0, 1),
                "s2_pct": round(r2 * 100.0, 1),
                "top1": round(hit / len(known_p) * 100.0, 1),
                "fix": fix,
                "brk": brk,
                "mcnemar_p": mcnemar_exact(brk, fix),
                "auroc": compute_auroc([1] * len(known_p) + [0] * len(unk_p), k_sc + u_sc),
                "unk_rej": unk_rej,
                "k_fp": k_fp,
                "jpy_std": round(calc_jpy(p_meta[fast_k], "parts", r1) + calc_jpy(p_meta[strong_k], "parts", r2), 1),
                "jpy_opt": round(calc_jpy(p_meta[fast_k], "parts", r1, True) + calc_jpy(p_meta[strong_k], "parts", r2, True), 1),
                "jpy_2027": round(calc_jpy(p_meta[fast_k], "parts", r1, False, True) + calc_jpy(p_meta[strong_k], "parts", r2, False, True), 1),
                "sec_gpu": round(0.08 + r1 * (p_meta[fast_k].get("measured_sec_per_query") or 0) + r2 * (p_meta[strong_k].get("measured_sec_per_query") or 0), 2),
            })

    # Claude 5.5 13-config adaptive low-margin summary (m < 0.015 = 26%)
    claude_adaptive = []
    if (CR_DIR / "answer_key.json").exists():
        cr_key = json.loads((CR_DIR / "answer_key.json").read_text(encoding="utf-8"))
        for row in bench.get("claude_rerank", {}).get("rows", []):
            cfg = f"{row['model']}-{row['effort']}"
            preds = {}
            for b in range(1, 5):
                fp = CR_DIR / "raw" / f"{cfg}_b{b}.json"
                if fp.exists():
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    ans = obj.get("answers", {})
                    if isinstance(ans, dict):
                        preds.update(ans)
                    elif isinstance(ans, list):
                        for a in ans:
                            preds[a["qid"]] = a
            if len(preds) != 100:
                continue
            h_dir = h_ss = 0
            for q, k in cr_key.items():
                p = preds[q]
                ans = p.get("pick", p.get("answer", "A")) if isinstance(p, dict) else p
                pid = k["letters"].get(str(ans).strip().upper(), k["published_top1"])
                if k["published_margin"] < 0.015:
                    h_dir += int(pid == k["kit"])
                    h_ss += int((k["published_top1"] if same_suit(pid, k["published_top1"]) else pid) == k["kit"])
                else:
                    h_dir += int(k["published_top1"] == k["kit"])
                    h_ss += int(k["published_top1"] == k["kit"])
            claude_adaptive.append({
                "config": cfg,
                "always_top1": row["top1"],
                "always_suit": row["suit_switch"],
                "m15_dir": round(h_dir, 1),
                "m15_suit": round(h_ss, 1),
                "jpy_all": row["cost_jpy_1k"],
                "jpy_26": round(row["cost_jpy_1k"] * 0.26, 1),
            })

    bench["adaptive_hybrid"] = {
        "date": "2026-12-06",
        "model_thrs": m_thrs,
        "parts_thrs": p_thrs,
        "model_error_concentration": {
            "total_step7_errors": 14,
            "fixable_in_cand": 10,
            "within_m015": 8,
            "within_m020": 9,
            "within_m0252": 10,
        },
        "parts_error_concentration": {
            "total_p5_errors": 16,
            "fixable_in_cand": 8,
            "within_m020": 7,
            "within_m040": 8,
        },
        "model_rows": model_rows,
        "parts_rows": parts_rows,
        "cascades_model": cascades_model,
        "cascades_parts": cascades_parts,
        "claude_adaptive": claude_adaptive,
    }

    BENCH_JSON.write_text(json.dumps(bench, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Updated {BENCH_JSON} with adaptive_hybrid ({len(model_rows)} model rows, {len(parts_rows)} parts rows, {len(cascades_model)} model cascades, {len(claude_adaptive)} claude rows).")


if __name__ == "__main__":
    main()
