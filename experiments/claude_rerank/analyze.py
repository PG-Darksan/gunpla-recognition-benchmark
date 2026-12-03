#!/usr/bin/env python3
"""Post-hoc analyses on top of score.py (NOT pre-specified; treat as exploratory).

Usage: python analyze.py <answer_key.json>
Reads results/summary.json, writes results/analysis.json and prints a digest.
  - published Step 7 per tier, oracle upper bound (published OR Claude correct)
  - alternative hybrid rules (high+medium confidence; small published margin)
  - agreement between effort levels of the same model, majority-vote ensembles
  - which queries the pre-specified hybrid changed, and the kits involved in Claude's breaks
"""
import json
import sys
from collections import Counter

from common import RESULTS, TIERS, load_published


def main():
    key = json.loads(open(sys.argv[1]).read())
    summ = json.loads((RESULTS / "summary.json").read_text())
    cfgs = summ["configs"]
    kits = {k["id"]: k for k in load_published()["kits"]}
    names = {i: k["name"] for i, k in kits.items()}

    def same_ms(a, b):
        """Same mobile suit (= same near-duplicate group; every UNIQUE kit is its own suit)."""
        return a == b or (kits[a]["group"] == kits[b]["group"] and kits[a]["group"] != "UNIQUE")
    qs = sorted(key)
    pub_ok = {q: key[q]["published_rank"] == 1 for q in qs}
    out = {"published": {"top1": sum(pub_ok.values()), "tiers": {
        t: round(100 * sum(pub_ok[q] for q in qs if key[q]["tier"] == t) / sum(key[q]["tier"] == t for q in qs), 1)
        for t in TIERS}}, "configs": {}, "ensembles": {}}

    pick = {c: {q: v["per_query"][q]["answer_kit"] for q in qs} for c, v in cfgs.items()}
    conf = {c: {q: v["per_query"][q]["confidence"] for q in qs} for c, v in cfgs.items()}
    ok = {c: {q: pick[c][q] == key[q]["kit"] for q in qs} for c in cfgs}

    for c in cfgs:
        hyb_hm = sum(ok[c][q] if conf[c][q] in ("high", "medium") else pub_ok[q] for q in qs)
        # override only when the embedding pipeline itself was unsure (margin below the median)
        hyb_margin = sum(ok[c][q] if (conf[c][q] == "high" or key[q]["published_margin"] < 0.0395) else pub_ok[q]
                         for q in qs)
        # Claude decides WHICH suit, the embedding pipeline decides WHICH grade/version of it:
        # follow Claude only when it moves the answer to a different mobile suit.
        ms_rule = {q: ok[c][q] if not same_ms(pick[c][q], key[q]["published_top1"]) else pub_ok[q] for q in qs}
        ms_rule_hc = {q: ok[c][q] if (conf[c][q] != "low" and not same_ms(pick[c][q], key[q]["published_top1"]))
                      else pub_ok[q] for q in qs}
        changed = [q for q in qs if conf[c][q] == "high" and pick[c][q] != key[q]["published_top1"]]
        breaks = [q for q in qs if pub_ok[q] and not ok[c][q]]
        out["configs"][c] = {
            "oracle_published_or_claude": sum(pub_ok[q] or ok[c][q] for q in qs),
            "hybrid_high_or_medium": hyb_hm,
            "hybrid_high_or_small_margin": hyb_margin,
            "suit_switch_rule": sum(ms_rule.values()),
            "suit_switch_rule_not_low_conf": sum(ms_rule_hc.values()),
            "suit_switch_overrides": sum(not same_ms(pick[c][q], key[q]["published_top1"]) for q in qs),
            "hybrid_overrides": [{"q": q, "kit": key[q]["kit"], "name": names[key[q]["kit"]],
                                  "published": names[key[q]["published_top1"]], "claude": names.get(pick[c][q]),
                                  "claude_correct": ok[c][q]} for q in changed],
            "breaks": [{"q": q, "kit": names[key[q]["kit"]], "claude": names.get(pick[c][q]),
                        "same_group": key[q]["group"] != "UNIQUE"} for q in breaks],
        }

    models = [m for m in ("opus", "sonnet", "haiku") if any(c.startswith(m + "-") for c in cfgs)]
    for m in models:
        cs = [c for c in cfgs if c.startswith(m + "-")]
        if len(cs) < 2:
            continue
        agree = sum(len({pick[c][q] for c in cs}) == 1 for q in qs)
        out["ensembles"][m] = {"configs": cs, "all_efforts_agree": agree}
    groups = {m: [c for c in cfgs if c.startswith(m + "-")] for m in models}
    groups["opus+sonnet"] = [c for c in cfgs if c.split("-")[0] in ("opus", "sonnet")]
    groups["all"] = list(cfgs)
    for g, cs in groups.items():
        if len(cs) < 2:
            continue
        vote_ok, vote_hyb = 0, 0
        for q in qs:
            cnt = Counter(pick[c][q] for c in cs)
            top, n = cnt.most_common(1)[0]
            # ties broken in favour of the published top-1
            if [v for v in cnt.values()].count(n) > 1 and cnt.get(key[q]["published_top1"], 0) == n:
                top = key[q]["published_top1"]
            vote_ok += top == key[q]["kit"]
            unanimous_high = all(conf[c][q] == "high" for c in cs) and n == len(cs)
            vote_hyb += (top == key[q]["kit"]) if unanimous_high else pub_ok[q]
        out["ensembles"].setdefault(g, {})
        out["ensembles"][g].update({"configs": cs, "majority_vote_top1": vote_ok, "unanimous_high_hybrid_top1": vote_hyb})

    (RESULTS / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("published", out["published"])
    for c, v in out["configs"].items():
        print(f"{c:14s} oracle={v['oracle_published_or_claude']} hyb(h+m)={v['hybrid_high_or_medium']} "
              f"hyb(h|margin)={v['hybrid_high_or_small_margin']} suit={v['suit_switch_rule']} suit(!low)={v['suit_switch_rule_not_low_conf']} n_sw={v['suit_switch_overrides']} overrides={[(o['q'], o['claude_correct']) for o in v['hybrid_overrides']]}")
    for g, v in out["ensembles"].items():
        print(g, {k: v[k] for k in v if k != "configs"})


if __name__ == "__main__":
    main()
