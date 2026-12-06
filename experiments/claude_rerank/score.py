#!/usr/bin/env python3
"""Score Claude re-ranking runs against the answer key; cost / latency / token summary.

Usage: python score.py <answer_key.json>
Reads results/raw/*.json, writes results/summary.json and prints a table.
"""
import glob
import json
import math
import sys
from collections import defaultdict

from common import RESULTS, TIERS

# USD per million tokens: Claude API list prices of the models the Claude Code aliases pointed to
# on the run date (2026-12-03; price table cached 2026-11-03).
# cache_read: opus/sonnet = 0.05x input, haiku = 0.1x; 5-minute cache write = 1.25x input.
PRICES = {
    "opus": {"in": 4.00, "out": 20.00, "cache_read": 0.20},
    "sonnet": {"in": 2.00, "out": 10.00, "cache_read": 0.10},
    "haiku": {"in": 0.10, "out": 0.50, "cache_read": 0.01},       # prompt <= 100K tokens
    "haiku>100k": {"in": 0.50, "out": 2.50, "cache_read": 0.05},  # prompt > 100K tokens
}
# Per-query input of a stand-alone API call = one sheet + its candidate names (measured, see sheet_tokens)
# + the task instructions (~650 tokens).
TEXT_TOKENS_PER_QUERY = 650


def call_cost(c):
    prompt = c["input_tokens"] + c["cache_creation_input_tokens"] + c["cache_read_input_tokens"]
    model = c["model"] + (">100k" if c["model"] == "haiku" and prompt > 100_000 else "")
    p = PRICES[model]
    return (c["input_tokens"] * p["in"] + c["cache_creation_input_tokens"] * p["in"] * 1.25
            + c["cache_read_input_tokens"] * p["cache_read"] + c["output_tokens"] * p["out"]) / 1e6


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for b (base right/new wrong) vs c (base wrong/new right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    key = json.loads(open(sys.argv[1]).read())
    runs = defaultdict(list)
    for f in sorted(glob.glob(str(RESULTS / "raw" / "*.json"))):
        r = json.loads(open(f).read())
        runs[r["config"]].append(r)

    pub_ok = {q: v["published_rank"] == 1 for q, v in key.items()}
    summary = {"published_step7_top1": sum(pub_ok.values()), "candidate_recall": sum(v["gt_letter"] is not None for v in key.values()),
               "configs": {}}
    # Input tokens of one contact sheet (+ its share of the candidate-name JSON), measured per model family
    # on "clean" batches: JSON read -> one call reading all 25 sheets -> answer. The context growth of the
    # answer call over the sheet-reading call, minus that call's own output (25 Read tool_use blocks),
    # is exactly what the 25 sheet reads added. Batches with re-reads, split reads or truncated
    # responses are excluded because their growth also contains re-reads / retained thinking.
    prompt = lambda c: c["input_tokens"] + c["cache_creation_input_tokens"] + c["cache_read_input_tokens"]
    clean = defaultdict(list)
    for rs in runs.values():
        for r in rs:
            cs = r["api_calls"]
            if len(cs) == 3 and r["image_reads"] == 25 and cs[1]["thinking_tokens"] == 0:
                clean[r["model"]].append((prompt(cs[2]) - prompt(cs[1]) - cs[1]["output_tokens"]
                                          + prompt(cs[1]) - prompt(cs[0]) - cs[0]["output_tokens"]) / 25)
    sheet_tokens = {m: sorted(v)[len(v) // 2] for m, v in clean.items()}
    summary["sheet_tokens_per_query"] = {m: round(v) for m, v in sheet_tokens.items()}
    summary["clean_batches_used"] = {m: len(v) for m, v in clean.items()}

    model_order, effort_order = ["opus", "sonnet", "haiku"], ["low", "medium", "high", "xhigh", "max"]
    ordered = sorted(runs, key=lambda c: (model_order.index(c.split("-")[0]), effort_order.index(c.split("-")[1])))
    for cfg in ordered:
        rs = runs[cfg]
        ans = {}
        for r in rs:
            ans.update(r["answers"])
        assert len(ans) == len(key), (cfg, len(ans))
        ok = {q: key[q]["letters"].get(a["answer"]) == key[q]["kit"] for q, a in ans.items()}
        conf = {q: a.get("confidence", "medium") for q, a in ans.items()}
        tiers = {t: round(100 * sum(ok[q] for q in key if key[q]["tier"] == t) / sum(key[q]["tier"] == t for q in key), 1) for t in TIERS}
        hard = [q for q in key if key[q]["group"] != "UNIQUE"]
        fixes = sum(ok[q] and not pub_ok[q] for q in key)
        breaks = sum(pub_ok[q] and not ok[q] for q in key)
        # hybrid: trust Claude only when it reports high confidence, otherwise keep published top-1
        hyb = {q: (ok[q] if conf[q] == "high" else pub_ok[q]) for q in key}
        hyb_changed = sum(conf[q] == "high" and key[q]["letters"].get(ans[q]["answer"]) != key[q]["published_top1"] for q in key)
        by_conf = {c: [ok[q] for q in key if conf[q] == c] for c in ("high", "medium", "low")}

        calls = [c for r in rs for c in r["api_calls"]]
        final_calls = [r["api_calls"][-1] for r in rs]
        img_tok = sheet_tokens[rs[0]["model"]]
        # Reasoning may also happen in intermediate turns -> count thinking of all calls,
        # plus the visible final answer (JSON) of the final call.
        think_per_q = sum(c["thinking_tokens"] for c in calls) / len(key)
        visible_per_q = sum(c["output_tokens"] - c["thinking_tokens"] for c in final_calls) / len(key)
        out_per_q = think_per_q + visible_per_q
        model = calls[-1]["model"]
        p = PRICES[model]
        api_in_per_q = img_tok + TEXT_TOKENS_PER_QUERY
        api_cost_per_q = (api_in_per_q * p["in"] + out_per_q * p["out"]) / 1e6
        wall_q = sum(r["wall_ms"] for r in rs) / len(key)
        summary["configs"][cfg] = {
            "model": model, "effort": rs[0]["effort"],
            "top1": sum(ok.values()), "tiers": tiers,
            "hard_group_top1": round(100 * sum(ok[q] for q in hard) / len(hard), 1),
            "fixes_vs_published": fixes, "breaks_vs_published": breaks,
            "mcnemar_p_vs_published": round(mcnemar_exact(breaks, fixes), 4),
            "hybrid_high_conf_top1": sum(hyb.values()),
            "hybrid_overrides": hyb_changed,
            "accuracy_by_confidence": {c: [sum(v), len(v)] for c, v in by_conf.items()},
            "usage_measured": {
                "api_calls": len(calls),
                "input_tokens": sum(c["input_tokens"] for c in calls),
                "cache_write_tokens": sum(c["cache_creation_input_tokens"] for c in calls),
                "cache_read_tokens": sum(c["cache_read_input_tokens"] for c in calls),
                "output_tokens": sum(c["output_tokens"] for c in calls),
                "thinking_tokens": sum(c["thinking_tokens"] for c in calls),
                "cost_usd": round(sum(call_cost(c) for c in calls), 4),
                "wall_ms_per_batch_mean": round(sum(r["wall_ms"] for r in rs) / len(rs)),
                "sheet_reads": sum(r["image_reads"] for r in rs),
                "max_output_tokens_single_call": max(c["output_tokens"] for c in calls),
                "final_call_ms_mean": round(sum(c["duration_ms"] for c in final_calls) / len(final_calls)),
            },
            "per_query_estimate": {
                "image_tokens": round(img_tok), "input_tokens": round(api_in_per_q),
                "output_tokens": round(out_per_q, 1), "thinking_tokens": round(think_per_q, 1),
                "wall_ms_amortised": round(wall_q),
                "api_cost_usd": round(api_cost_per_q, 6),
                "api_cost_usd_per_1000": round(api_cost_per_q * 1000, 3),
            },
            "per_query": {q: {"answer_kit": key[q]["letters"].get(a["answer"]), "ok": ok[q], "confidence": conf[q]}
                          for q, a in sorted(ans.items())},
        }
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"published Step7 top-1 = {summary['published_step7_top1']}/100, candidate recall = {summary['candidate_recall']}/100")
    for cfg, s in summary["configs"].items():
        u, e = s["usage_measured"], s["per_query_estimate"]
        print(f"{cfg:14s} top1={s['top1']:3d} T1-4={list(s['tiers'].values())} fix={s['fixes_vs_published']} brk={s['breaks_vs_published']} "
              f"p={s['mcnemar_p_vs_published']} hyb={s['hybrid_high_conf_top1']} conf={s['accuracy_by_confidence']} | "
              f"run=${u['cost_usd']:.3f} in/q={e['input_tokens']} out/q={e['output_tokens']} think/q={e['thinking_tokens']} wall/q={e['wall_ms_amortised']} "
              f"api$/1k={e['api_cost_usd_per_1000']}")


if __name__ == "__main__":
    main()
