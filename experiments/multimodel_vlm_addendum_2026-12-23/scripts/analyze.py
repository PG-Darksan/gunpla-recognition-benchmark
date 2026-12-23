#!/usr/bin/env python3
"""Unified analysis: official metrics (benchmark's own scorer) for archived 9 models + new models,
plus added rigor: Wilson CIs, exact McNemar (vs baseline and pairwise), bootstrap AUROC CIs,
error taxonomy, agreement gate, ensembles, re-shuffle replication, zero-shot ablation."""
import importlib.util, json, math, random, shutil, sys
from pathlib import Path
REPO = Path("/home/user/gunpla-recognition-benchmark")
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
RES_ALL = WORK / "results_all"

NEW_MODELS = {
    "claude-fable-5-2": {
        "display_name": "Claude Fable 5.2", "api_model_id": "claude-fable-5-2",
        "swarm_model_id": "claude-code-subagent:fable", "vendor": "Anthropic", "family": "Claude Fable 5",
        "effort": "default(未指定)", "in_usd": 8.00, "out_usd": 40.00, "cached_usd": 0.20,
        "model_in_tok": 2000, "parts_in_tok": 1400, "out_tok_std": 550, "out_tok_opt": 135,
        "price_note": "公式定価 $8.00/$40.00（2026-12 時点・Anthropic 最上位）",
    },
    "claude-opus-5-6": {
        "display_name": "Claude Opus 5.6", "api_model_id": "claude-opus-5-6",
        "swarm_model_id": "claude-code-subagent:opus", "vendor": "Anthropic", "family": "Claude 5.6",
        "effort": "default(未指定)", "in_usd": 4.00, "out_usd": 20.00, "cached_usd": 0.20,
        "model_in_tok": 2000, "parts_in_tok": 1400, "out_tok_std": 120, "out_tok_opt": 75,
        "price_note": "公式定価 $4.00/$20.00",
    },
    "claude-sonnet-5-6": {
        "display_name": "Claude Sonnet 5.6", "api_model_id": "claude-sonnet-5-6",
        "swarm_model_id": "claude-code-subagent:sonnet", "vendor": "Anthropic", "family": "Claude 5.6",
        "effort": "default(未指定)", "in_usd": 2.00, "out_usd": 10.00, "cached_usd": 0.10,
        "model_in_tok": 2000, "parts_in_tok": 1400, "out_tok_std": 110, "out_tok_opt": 70,
        "price_note": "公式定価 $2.00/$10.00",
    },
    "claude-haiku-5-5": {
        "display_name": "Claude Haiku 5.5", "api_model_id": "claude-haiku-5-5",
        "swarm_model_id": "claude-code-subagent:haiku", "vendor": "Anthropic", "family": "Claude 5.5",
        "effort": "default(未指定)", "in_usd": 0.10, "out_usd": 0.50, "cached_usd": 0.01,
        "model_in_tok": 2000, "parts_in_tok": 1400, "out_tok_std": 100, "out_tok_opt": 70,
        "price_note": "公式定価 $0.10/$0.50",
    },
}

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round((c - h) * 100, 1), round((c + h) * 100, 1))

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return round(min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)), 4)

def auroc(pos, neg):
    if not pos or not neg: return 0.5
    s = 0.0
    for a in pos:
        for b in neg:
            s += 1.0 if a > b else (0.5 if a == b else 0.0)
    return s / (len(pos) * len(neg))

def boot_auroc(pos, neg, reps=2000, seed=7):
    rng = random.Random(seed); vals = []
    for _ in range(reps):
        p = [pos[rng.randrange(len(pos))] for _ in pos]; n = [neg[rng.randrange(len(neg))] for _ in neg]
        vals.append(auroc(p, n))
    vals.sort()
    return (round(vals[int(0.025 * reps)], 3), round(vals[int(0.975 * reps) - 1], 3))

def load_scorer():
    spec = importlib.util.spec_from_file_location("score_orig", REPO / "scripts" / "score_multimodel_eval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def stage_results():
    """results_all/<suite>/<key>_bN.json = archived 9 models + this session's run1 outputs."""
    if RES_ALL.exists(): shutil.rmtree(RES_ALL)
    for suite in ("model_id", "parts_id"):
        d = RES_ALL / suite; d.mkdir(parents=True)
        for p in (REPO / "experiments/multimodel_vlm/raw" / suite).glob("*_b?.json"):
            shutil.copyfile(p, d / p.name)
        for run in ("run1", "c_opus", "c_sonnet", "c_haiku"):
            for p in (WORK / "results" / run / suite).glob("*_b?.json"):
                shutil.copyfile(p, d / p.name)

def load_preds(dirpath, key):
    preds, secs, usage = {}, [], []
    for b in range(1, 5):
        fp = dirpath / f"{key}_b{b}.json"
        if not fp.exists(): return None
        o = json.loads(fp.read_text(encoding="utf-8"))
        preds.update(o["answers"] if "answers" in o else o)
        if o.get("elapsed_sec"): secs.append(float(o["elapsed_sec"]))
        if o.get("usage"): usage.append(o["usage"])
    return {"preds": preds, "secs": secs, "usage": usage}

def main():
    stage_results()
    S = load_scorer(); S.RES_DIR = RES_ALL; S.KEY_DIR = WORK / "secret_keys"
    S.MODEL_REGISTRY.update(NEW_MODELS)
    order = list(S.MODEL_ORDER) + [k for k in NEW_MODELS if (RES_ALL / "model_id" / f"{k}_b4.json").exists() or (RES_ALL / "parts_id" / f"{k}_b4.json").exists()]
    bench = json.loads((REPO / "docs/data/benchmark_data.json").read_text(encoding="utf-8"))
    kit = {k["id"]: k for k in bench["kits"]}
    MK = json.loads((S.KEY_DIR / "model_id_keys.json").read_text()); PK = json.loads((S.KEY_DIR / "parts_id_keys.json").read_text())
    # measured output tokens for new models -> registry (API-equivalent, incl. thinking)
    measured = {}
    for key in NEW_MODELS:
        for suite, n in (("model_id", 120), ("parts_id", 100)):
            L = load_preds(RES_ALL / suite, key)
            if L and len(L["usage"]) == 4:
                out = sum(u["output"] for u in L["usage"]); th = sum(u["thinking"] for u in L["usage"])
                measured[(key, suite)] = {"out_per_q": round(out / n, 1), "think_per_q": round(th / n, 1),
                                          "api_calls": sum(u["api_calls"] for u in L["usage"]),
                                          "cache_write": sum(u["cache_write"] for u in L["usage"]),
                                          "cache_read": sum(u["cache_read"] for u in L["usage"]),
                                          "input": sum(u["input"] for u in L["usage"]), "output": out, "thinking": th,
                                          "elapsed_total": round(sum(L["secs"]), 1), "sec_per_q": round(sum(L["secs"]) / n, 2)}
    A = {"models": {}, "order": order, "measured_usage": {f"{k}|{s}": v for (k, s), v in measured.items()}}

    def id_m(k, p): return k["letter_map"].get(str(p.get("best", "A")).strip().upper(), k["step7_top1_id"])
    def id_p(k, p): return k["letter_map"].get(str(p.get("best", "A")).strip().upper(), k["p5_top1_id"])
    mk_known = [q for q in MK if MK[q]["kind"] == "known"]; mk_unk = [q for q in MK if MK[q]["kind"] == "unknown"]
    pk_known = [q for q in PK if PK[q]["kind"] == "known"]; pk_unk = [q for q in PK if PK[q]["kind"] == "unknown"]
    base_m = {q: MK[q]["step7_top1_id"] == MK[q]["true_id"] for q in mk_known}
    base_p = {q: PK[q]["p5_top1_id"] == PK[q]["true_id"] for q in pk_known}
    corr_m, corr_p, pred_m, pred_p, raw_m, raw_p = {}, {}, {}, {}, {}, {}

    for key in order:
        rec = {"key": key, **S.MODEL_REGISTRY[key]}
        # per-suite measured out tokens override for new models so the official cost formula uses measurements
        Lm = load_preds(RES_ALL / "model_id", key); Lp = load_preds(RES_ALL / "parts_id", key)
        if Lm:
            if (key, "model_id") in measured: S.MODEL_REGISTRY[key]["out_tok_std"] = round(measured[(key, "model_id")]["out_per_q"])
            row = S.score_model_id_run(key, MK, kit)
            P = Lm["preds"]; raw_m[key] = P
            pred_m[key] = {q: id_m(MK[q], P[q]) for q in MK}
            corr_m[key] = {q: pred_m[key][q] == MK[q]["true_id"] for q in mk_known}
            k = sum(corr_m[key].values())
            tax = {"out_of_candidates": 0, "same_ms_wrong_grade": 0, "different_ms": 0}
            for q in mk_known:
                if corr_m[key][q]: continue
                kk = MK[q]
                if kk["gt_letter"] is None: tax["out_of_candidates"] += 1
                elif kit[pred_m[key][q]]["group"] == kk["group"] and kk["group"] != "UNIQUE": tax["same_ms_wrong_grade"] += 1
                else: tax["different_ms"] += 1
            agree = [q for q in mk_known if pred_m[key][q] == MK[q]["step7_top1_id"]]
            dis = [q for q in mk_known if q not in set(agree)]
            ks = [S.open_set_score(P[q]) for q in mk_known]; us = [S.open_set_score(P[q]) for q in mk_unk]
            known_false_reject = sum(1 for q in mk_known if not bool(P[q].get("in_catalog", True)))
            # accept-rate operating point: threshold keeping >=95% of knowns
            thr95 = sorted(ks)[int(0.05 * len(ks))]
            rec["model_id"] = {**row, "top1_n": k, "top1_ci": wilson(k, len(mk_known)),
                "in_cand_acc": round(sum(corr_m[key][q] for q in mk_known if MK[q]["gt_letter"]) / 96 * 100, 1),
                "error_taxonomy": tax,
                "agree_gate": {"n_agree": len(agree), "acc_agree": round(sum(corr_m[key][q] for q in agree) / max(1, len(agree)) * 100, 1),
                               "n_disagree": len(dis), "vlm_acc_disagree": round(sum(corr_m[key][q] for q in dis) / max(1, len(dis)) * 100, 1),
                               "base_acc_disagree": round(sum(base_m[q] for q in dis) / max(1, len(dis)) * 100, 1)},
                "auroc_ci": boot_auroc(ks, us), "known_false_reject": known_false_reject,
                "unk_rej_at_95known": sum(1 for s in us if s < thr95), "thr95": thr95}
        if Lp:
            if (key, "parts_id") in measured: S.MODEL_REGISTRY[key]["out_tok_std"] = round(measured[(key, "parts_id")]["out_per_q"])
            row = S.score_parts_id_run(key, PK)
            P = Lp["preds"]; raw_p[key] = P
            pred_p[key] = {q: id_p(PK[q], P[q]) for q in PK}
            corr_p[key] = {q: pred_p[key][q] == PK[q]["true_id"] for q in pk_known}
            k = sum(corr_p[key].values())
            agree = [q for q in pk_known if pred_p[key][q] == PK[q]["p5_top1_id"]]; dis = [q for q in pk_known if q not in set(agree)]
            ks = [S.open_set_score(P[q]) for q in pk_known]; us = [S.open_set_score(P[q]) for q in pk_unk]
            thr95 = sorted(ks)[int(0.05 * len(ks))]
            rec["parts_id"] = {**row, "top1_n": k, "top1_ci": wilson(k, len(pk_known)),
                "error_taxonomy": {"out_of_candidates": sum(1 for q in pk_known if not corr_p[key][q] and PK[q]["gt_letter"] is None),
                                   "in_candidates_wrong": sum(1 for q in pk_known if not corr_p[key][q] and PK[q]["gt_letter"] is not None)},
                "agree_gate": {"n_agree": len(agree), "acc_agree": round(sum(corr_p[key][q] for q in agree) / max(1, len(agree)) * 100, 1),
                               "n_disagree": len(dis), "vlm_acc_disagree": round(sum(corr_p[key][q] for q in dis) / max(1, len(dis)) * 100, 1),
                               "base_acc_disagree": round(sum(base_p[q] for q in dis) / max(1, len(dis)) * 100, 1)},
                "auroc_ci": boot_auroc(ks, us), "known_false_reject": sum(1 for q in pk_known if not bool(P[q].get("in_catalog", True))),
                "unk_rej_at_95known": sum(1 for s in us if s < thr95), "thr95": thr95}
        A["models"][key] = rec

    # baselines
    kb = sum(base_m.values()); pb = sum(base_p.values())
    A["baseline"] = {"model_id": {"top1": kb, "ci": wilson(kb, 100), "tiers": {}}, "parts_id": {"top1_n": pb, "top1": round(pb / 80 * 100, 1), "ci": wilson(pb, 80)}}
    for t in ("T1_pose", "T2_closeup", "T3_wild_bg", "T4_hard_deg"):
        qs = [q for q in mk_known if MK[q]["eval_tier"] == t]
        A["baseline"]["model_id"]["tiers"][t] = round(sum(base_m[q] for q in qs) / len(qs) * 100, 1)
    A["ceiling"] = {"model_id_in_candidates": sum(1 for q in mk_known if MK[q]["gt_letter"]), "parts_id_in_candidates": sum(1 for q in pk_known if PK[q]["gt_letter"])}

    # pairwise McNemar matrix (known items)
    def pair(ca, cb):
        b = sum(1 for q in ca if ca[q] and not cb[q]); c = sum(1 for q in ca if cb[q] and not ca[q])
        return {"a_only": b, "b_only": c, "p": mcnemar(b, c)}
    A["pairwise_model"] = {a: {b: pair(corr_m[a], corr_m[b]) for b in corr_m if b != a} for a in corr_m}
    A["pairwise_parts"] = {a: {b: pair(corr_p[a], corr_p[b]) for b in corr_p if b != a} for a in corr_p}

    # ensembles on known items
    def vote(keys, preds, K, qs, base_field):
        hit = 0
        for q in qs:
            cnt = {}
            for kx in keys: cnt[preds[kx][q]] = cnt.get(preds[kx][q], 0) + 1
            top = max(cnt.values()); win = [i for i, v in cnt.items() if v == top]
            pick = win[0] if len(win) == 1 else (K[q][base_field] if K[q][base_field] in win else preds[keys[0]][q])
            hit += pick == K[q]["true_id"]
        return hit
    ens = {}
    strong = [k for k in ("claude-fable-5-2", "gemini-4-carbon-medium", "gemini-4-neon-medium", "gemini-4-hydrogen-medium", "gemini-3.8-flash-tiered", "claude-opus-5-6", "claude-sonnet-5-6", "claude-sonnet-5-5-medium", "claude-opus-5-5-medium") if k in pred_m and k in pred_p]
    def with_base(preds, K, qs, field): return {q: K[q][field] for q in qs}
    pm = dict(pred_m); pm["__base__"] = with_base(pred_m, MK, MK, "step7_top1_id")
    pp = dict(pred_p); pp["__base__"] = with_base(pred_p, PK, PK, "p5_top1_id")
    combos = {"Fable+Carbon+ベクトル": ["claude-fable-5-2", "gemini-4-carbon-medium", "__base__"],
              "Fable+Neon+ベクトル": ["claude-fable-5-2", "gemini-4-neon-medium", "__base__"],
              "Carbon+Neon+ベクトル": ["gemini-4-carbon-medium", "gemini-4-neon-medium", "__base__"],
              "Fable+Carbon+Neon": ["claude-fable-5-2", "gemini-4-carbon-medium", "gemini-4-neon-medium"],
              "上位5 VLM 多数決": strong[:5]}
    for name, ks in combos.items():
        if all(k in pm and k in pp for k in ks):
            ens[name] = {"model_id": vote(ks, pm, MK, mk_known, "step7_top1_id"), "parts_id": round(vote(ks, pp, PK, pk_known, "p5_top1_id") / 80 * 100, 1), "members": ks}
    oracle_keys = [k for k in strong if k in corr_m]
    ens["Oracle（いずれかが正解）"] = {"model_id": sum(1 for q in mk_known if base_m[q] or any(corr_m[k][q] for k in oracle_keys)),
                                 "parts_id": round(sum(1 for q in pk_known if base_p[q] or any(corr_p[k][q] for k in oracle_keys)) / 80 * 100, 1), "members": oracle_keys + ["__base__"]}
    A["ensembles"] = ens
    # hardest items: who fails
    A["all_fail_model"] = [{"qid": q, "name": MK[q]["name"], "tier": MK[q]["eval_tier"], "in_cand": MK[q]["gt_letter"] is not None} for q in mk_known if not base_m[q] and not any(corr_m[k][q] for k in oracle_keys)]

    # Fable detail tables
    F = "claude-fable-5-2"
    if F in corr_m:
        det = []
        for q in mk_known:
            if corr_m[F][q] and base_m[q]: continue
            kk = MK[q]
            det.append({"qid": q, "true": kk["name"], "tier": kk["eval_tier"], "step7_top1": kit[kk["step7_top1_id"]]["name"], "step7_ok": base_m[q],
                        "fable_pick": kit[pred_m[F][q]]["name"], "fable_ok": corr_m[F][q], "conf": raw_m[F][q].get("confidence"), "in_catalog": raw_m[F][q].get("in_catalog"),
                        "in_cand": kk["gt_letter"] is not None, "margin": kk["step7_margin"]})
        A["fable_model_detail"] = det
        A["fable_unknown_model"] = [{"qid": q, "name": MK[q]["name"], "difficulty": MK[q].get("difficulty"), "closest": kit[MK[q]["closest_cat_id"]]["name"],
                                     "in_catalog": raw_m[F][q].get("in_catalog"), "conf": raw_m[F][q].get("confidence")} for q in mk_unk]
        # confidence calibration bins (known)
        bins = {}
        for q in mk_known:
            c = float(raw_m[F][q].get("confidence", 0)); inc = bool(raw_m[F][q].get("in_catalog", True))
            b = "≥0.90" if (inc and c >= 0.9) else ("0.70–0.89" if (inc and c >= 0.7) else ("<0.70" if inc else "カタログ外と判定"))
            bins.setdefault(b, [0, 0]); bins[b][0] += corr_m[F][q]; bins[b][1] += 1
        A["fable_calibration_model"] = bins
    if F in corr_p:
        bins = {}
        for q in pk_known:
            c = float(raw_p[F][q].get("confidence", 0)); inc = bool(raw_p[F][q].get("in_catalog", True))
            b = "≥0.90" if (inc and c >= 0.9) else ("0.70–0.89" if (inc and c >= 0.7) else ("<0.70" if inc else "カタログ外と判定"))
            bins.setdefault(b, [0, 0]); bins[b][0] += corr_p[F][q]; bins[b][1] += 1
        A["fable_calibration_parts"] = bins
        A["fable_parts_detail"] = [{"qid": q, "true": f"{PK[q]['kit_name']} / {PK[q]['part_code']} {PK[q]['name_jp']}", "tier": PK[q]["primary_tier"], "p5_ok": base_p[q], "fable_ok": corr_p[F][q],
                                    "in_cand": PK[q]["gt_letter"] is not None, "conf": raw_p[F][q].get("confidence"), "in_catalog": raw_p[F][q].get("in_catalog")} for q in pk_known if not (corr_p[F][q] and base_p[q])]

    # ---- replication (re-shuffled) ----
    rep = {}
    for key in NEW_MODELS:
        for suite, K1, known, idf in (("model_id", MK, mk_known, id_m), ("parts_id", PK, pk_known, id_p)):
            kf = WORK / "secret_keys_reshuffle" / f"{suite}_keys.json"
            L2 = None
            for run in ("run2", "c_opus2", "c_sonnet2", "c_haiku2"):
                d2 = WORK / "results" / run / suite
                if d2.exists() and load_preds(d2, key): L2 = load_preds(d2, key)
            L1 = load_preds(RES_ALL / suite, key)
            if not (L1 and L2): continue
            K2 = json.loads(kf.read_text())
            by_true2 = {K2[q]["true_id"]: q for q in K2}
            same = both_ok = ok1 = ok2 = inc_same = 0; n = 0; flips = []
            for q1 in K1:
                q2 = by_true2[K1[q1]["true_id"]]
                a1 = idf(K1[q1], L1["preds"][q1]); a2 = idf(K2[q2], L2["preds"][q2])
                inc_same += bool(L1["preds"][q1].get("in_catalog", True)) == bool(L2["preds"][q2].get("in_catalog", True))
                if K1[q1]["kind"] != "known": continue
                n += 1; same += a1 == a2
                c1 = a1 == K1[q1]["true_id"]; c2 = a2 == K1[q1]["true_id"]
                ok1 += c1; ok2 += c2; both_ok += c1 and c2
                if c1 != c2: flips.append({"true": K1[q1].get("name") or K1[q1].get("name_jp"), "run1_ok": c1, "run2_ok": c2})
            unk1 = sum(1 for q in K1 if K1[q]["kind"] == "unknown" and not bool(L1["preds"][q].get("in_catalog", True)))
            unk2 = sum(1 for q in K2 if K2[q]["kind"] == "unknown" and not bool(L2["preds"][q].get("in_catalog", True)))
            ks2 = [S.open_set_score(L2["preds"][q]) for q in K2 if K2[q]["kind"] == "known"]; us2 = [S.open_set_score(L2["preds"][q]) for q in K2 if K2[q]["kind"] == "unknown"]
            rep[f"{key}|{suite}"] = {"n_known": n, "run1_top1": round(ok1 / n * 100, 1), "run2_top1": round(ok2 / n * 100, 1), "same_answer": same, "same_answer_pct": round(same / n * 100, 1),
                                     "both_correct": both_ok, "flips": flips, "mcnemar_p": mcnemar(sum(1 for f in flips if f["run1_ok"]), sum(1 for f in flips if f["run2_ok"])),
                                     "in_catalog_agree": inc_same, "n_all": len(K1), "unk_rej_run1": unk1, "unk_rej_run2": unk2, "run2_auroc": round(auroc(ks2, us2), 4),
                                     "run2_sec_per_q": round(sum(L2["secs"]) / len(K1), 2) if len(L2["secs"]) == 4 else None}
    A["replication"] = rep

    # ---- zero-shot (no candidates, names only) ----
    zs = {}
    zk_path = WORK / "secret_keys_zeroshot" / "zeroshot_keys.json"
    if zk_path.exists():
        ZK = json.loads(zk_path.read_text()); c2k = ZK["cid_to_kid"]; keysz = ZK["keys"]
        for key in NEW_MODELS:
            L = None
            for run in ("zeroshot", "c_opus_zs", "c_sonnet_zs", "c_haiku_zs"):
                dz = WORK / "results" / run / "zeroshot"
                if dz.exists() and load_preds(dz, key): L = load_preds(dz, key)
            if not L: continue
            P = L["preds"]; known = [q for q in keysz if keysz[q]["kind"] == "known"]; unk = [q for q in keysz if keysz[q]["kind"] == "unknown"]
            exact = ms = 0; tiers = {}; tiers_ms = {}; wrong_grade = 0
            for q in known:
                kid = c2k.get(str(P[q].get("best", "")).strip().upper()); kk = keysz[q]
                e = kid == kk["true_id"]
                same_ms = e or (kid in kit and kk["group"] != "UNIQUE" and kit[kid]["group"] == kk["group"])
                exact += e; ms += same_ms; wrong_grade += (same_ms and not e)
                tiers.setdefault(kk["eval_tier"], []).append(int(e)); tiers_ms.setdefault(kk["eval_tier"], []).append(int(same_ms))
            ks = [S.open_set_score(P[q]) for q in known]; us = [S.open_set_score(P[q]) for q in unk]
            zs[key] = {"top1": exact, "top1_ci": wilson(exact, len(known)), "ms_level": ms, "same_ms_wrong_grade": wrong_grade, "other_wrong": len(known) - ms,
                       "tiers": {t: round(sum(v) / len(v) * 100, 1) for t, v in sorted(tiers.items())}, "tiers_ms": {t: round(sum(v) / len(v) * 100, 1) for t, v in sorted(tiers_ms.items())},
                       "unk_rejected": sum(1 for q in unk if not bool(P[q].get("in_catalog", True))), "known_false_reject": sum(1 for q in known if not bool(P[q].get("in_catalog", True))),
                       "auroc": round(auroc(ks, us), 4), "sec_per_q": round(sum(L["secs"]) / len(keysz), 2) if len(L["secs"]) == 4 else None,
                       "out_per_q": round(sum(u["output"] for u in L["usage"]) / len(keysz), 1) if L["usage"] else None}
    A["zeroshot"] = zs

    (WORK / "analysis.json").write_text(json.dumps(A, ensure_ascii=False, indent=1), encoding="utf-8")
    # ---- print ----
    print(f"Baseline: Step7 {kb}/100 CI{A['baseline']['model_id']['ci']} | P-Step5 {pb}/80 CI{A['baseline']['parts_id']['ci']}")
    print("\nMODEL-ID")
    for key in order:
        r = A["models"][key].get("model_id")
        if not r: continue
        print(f" {A['models'][key]['display_name']:22s} top1={r['always']['top1']:5.1f} CI{r['top1_ci']} inCand={r['in_cand_acc']:5.1f} cond={r['cond_margin']['top1']:5.1f} suit={r['suit_switch']['top1']:5.1f} conf90={r['hyb_conf90']['top1']:5.1f} "
              f"fix/brk={r['always']['fixes']}/{r['always']['breaks']} p={r['always']['mcnemar_p']} tiers={list(r['always']['tiers'].values())} tax={list(r['error_taxonomy'].values())} "
              f"AUC={r['open_set']['auroc']:.3f}{r['auroc_ci']} unk={r['open_set']['direct_unk_rejected']}/20 kFR={r['known_false_reject']} agree={r['agree_gate']['n_agree']}@{r['agree_gate']['acc_agree']} sec={r['measured_sec_per_query']} ¥all={r['api_cost']['always_jpy_1k']} ¥cond={r['api_cost']['cond_jpy_1k']}")
    print("\nPARTS-ID")
    for key in order:
        r = A["models"][key].get("parts_id")
        if not r: continue
        print(f" {A['models'][key]['display_name']:22s} top1={r['always']['top1']:5.1f} CI{r['top1_ci']} inCand={r['always']['in_cand_acc']:5.1f} cond={r['cond_margin']['top1']:5.1f} fix/brk={r['always']['fixes']}/{r['always']['breaks']} p={r['always']['mcnemar_p']} "
              f"tiers={list(r['always']['tiers'].values())} AUC={r['open_set']['auroc']:.3f}{r['auroc_ci']} unk={r['open_set']['direct_unk_rejected']}/20 kFR={r['known_false_reject']} agree={r['agree_gate']['n_agree']}@{r['agree_gate']['acc_agree']} sec={r['measured_sec_per_query']} ¥all={r['api_cost']['always_jpy_1k']} ¥cond={r['api_cost']['cond_jpy_1k']}")
    print("\nENSEMBLES", json.dumps(ens, ensure_ascii=False))
    print("REPLICATION", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'flips'} for k, v in rep.items()}, ensure_ascii=False))
    print("ZEROSHOT", json.dumps(zs, ensure_ascii=False))
    print("MEASURED", json.dumps(A["measured_usage"], ensure_ascii=False))
    print("ALL-FAIL(model)", len(A["all_fail_model"]))

if __name__ == "__main__":
    main()
