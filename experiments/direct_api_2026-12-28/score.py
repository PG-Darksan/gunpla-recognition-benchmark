#!/usr/bin/env python3
"""API 直接呼び出しの結果を採点し、同じ問題を Claude Code のサブエージェントで解いた 12/23 の結果（c_opus）と比べる。
使い方: score.py <run名>  → results/<run>/summary.json
正解率は 12/23 と同じ数え方（正解が候補に無い問題も分母に入れる）。元の採点コード（scripts/score_multimodel_eval.py）とも突き合わせる。"""
import importlib.util, json, math, statistics as st, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OLD = REPO / "experiments/multimodel_vlm_addendum_2026-12-23"
run = sys.argv[1]; CFG = json.loads((HERE / "config.json").read_text()); JPY = CFG["usd_jpy"]
spec = importlib.util.spec_from_file_location("score_orig", REPO / "scripts/score_multimodel_eval.py"); so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
kits = {k["id"]: k for k in json.loads((REPO / "docs/data/benchmark_data.json").read_text(encoding="utf-8"))["kits"]}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round((c - h) * 100, 1), round((c + h) * 100, 1)]
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def auroc(pos, neg): return sum((a > b) + .5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))

def score(ans, keys, base, tier):
    kn = [q for q in keys if keys[q]["kind"] == "known"]; un = [q for q in keys if keys[q]["kind"] == "unknown"]
    hit = {q: keys[q]["letter_map"].get(ans[q]["best"]) == keys[q]["true_id"] for q in kn}; T = {}
    for q in kn: T.setdefault(keys[q][tier], []).append(hit[q])
    k = sum(hit.values()); s = lambda q: so.open_set_score(ans[q]); reach = [q for q in kn if keys[q]["gt_letter"]]
    return hit, {"correct": k, "n": len(kn), "top1": round(k / len(kn) * 100, 1), "ci95": wilson(k, len(kn)), "tiers": {t: f"{sum(v)}/{len(v)}" for t, v in sorted(T.items())},
                 "within_candidates": f"{sum(hit[q] for q in reach)}/{len(reach)}", "vector_only_top1": round(sum(keys[q][base] == keys[q]["true_id"] for q in kn) / len(kn) * 100, 1),
                 "unknown_rejected": f"{sum(not ans[q]['in_catalog'] for q in un)}/{len(un)}", "known_wrongly_rejected": f"{sum(not ans[q]['in_catalog'] for q in kn)}/{len(kn)}",
                 "auroc": round(auroc([s(q) for q in kn], [s(q) for q in un]), 3)}

S = {"run": run, "suites": {}}; tot = 0
for suite, base, tier, name in (("model_id", "step7_top1_id", "eval_tier", "name"), ("parts_id", "p5_top1_id", "primary_tier", "name_jp")):
    p = HERE / "results" / run / f"{suite}.jsonl"
    if not p.exists(): continue
    R = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]; A = {r["qid"]: r["answer"] for r in R if r["answer"]}
    keys = json.loads((OLD / "secret_keys" / f"{suite}_keys.json").read_text(encoding="utf-8")); assert set(A) == set(keys), "未回答が有る"
    B, U, sec = {}, [], 0
    for b in range(1, 5):
        d = json.loads((OLD / "results/c_opus" / suite / f"claude-opus-5-6_b{b}.json").read_text(encoding="utf-8")); B.update(d["answers"]); U.append(d["usage"]); sec += d["elapsed_sec"]
    hd, D = score(A, keys, base, tier); hc, C = score(B, keys, base, tier)
    only_d = [q for q in hd if hd[q] and not hc[q]]; only_c = [q for q in hd if hc[q] and not hd[q]]; diff = [q for q in keys if A[q]["best"] != B[q]["best"]]
    # 元の採点コードとの突き合わせ
    with tempfile.TemporaryDirectory() as t:
        so.RES_DIR = Path(t); so.MODEL_REGISTRY["x"] = dict(next(iter(so.MODEL_REGISTRY.values()))); (Path(t) / suite).mkdir(); qs = list(keys); m = -(-len(qs) // 4)
        for b in range(4): (Path(t) / suite / f"x_b{b+1}.json").write_text(json.dumps({"answers": {q: A[q] for q in qs[b*m:(b+1)*m]}}))
        o = so.score_model_id_run("x", keys, kits) if suite == "model_id" else so.score_parts_id_run("x", keys)
        assert o["always"]["top1"] == D["top1"], (o["always"]["top1"], D["top1"])
    v = lambda f: [f(r) for r in R]; think = v(lambda r: r["usage"]["output_tokens_details"]["thinking_tokens"]); usd = sum(v(lambda r: r["usd"])); tot += usd; secs = sorted(v(lambda r: r["sec"]))
    price = dict(input=4, output=20, cache_write=5, cache_read=.2); cc = sum(u[k] * price[k] for u in U for k in price) / 1e6
    S["suites"][suite] = {"direct_api": D, "claude_code_1223": C, "same_answer": f"{len(keys) - len(diff)}/{len(keys)}", "same_answer_known": f"{sum(A[q]['best'] == B[q]['best'] for q in hd)}/{len(hd)}",
        "only_direct_correct": [f"{q} {keys[q][name]}" for q in only_d], "only_claude_code_correct": [f"{q} {keys[q][name]}" for q in only_c], "mcnemar_p": round(mcnemar(len(only_d), len(only_c)), 3),
        "mcnemar_p_vs_vector_only": round(mcnemar(sum(hd[q] and keys[q][base] != keys[q]["true_id"] for q in hd), sum(not hd[q] and keys[q][base] == keys[q]["true_id"] for q in hd)), 4),
        "wrong_direct": [f"{q} 正解={keys[q][name]} 候補内={'有' if keys[q]['gt_letter'] else '無'}" for q in hd if not hd[q]],
        "direct_usage": {"requests": len(R), "input_tokens": sum(v(lambda r: r["usage"]["input_tokens"])), "output_tokens": sum(v(lambda r: r["usage"]["output_tokens"])), "thinking_tokens": sum(think), "questions_with_thinking": sum(t > 0 for t in think),
                         "usd": round(usd, 4), "jpy": round(usd * JPY, 1), "jpy_per_question": round(usd * JPY / len(keys), 2), "sec_median": round(st.median(secs), 2), "sec_mean": round(st.mean(secs), 2), "sec_p95": secs[int(len(secs) * .95) - 1], "waits": sum(v(lambda r: r["waits"]))},
        "claude_code_1223_usage": {"input_side_tokens": sum(u["input"] + u["cache_write"] + u["cache_read"] for u in U), "output_tokens": sum(u["output"] for u in U), "thinking_tokens": sum(u["thinking"] for u in U), "usd_list_price": round(cc, 4), "jpy_list_price": round(cc * JPY, 1), "jpy_per_question": round(cc * JPY / len(keys), 2), "sec_per_question": round(sec / len(keys), 2)}}
S["total_usd"] = round(tot, 4); S["total_jpy"] = round(tot * JPY, 1)
(HERE / "results" / run / "summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(S, ensure_ascii=False, indent=1))
