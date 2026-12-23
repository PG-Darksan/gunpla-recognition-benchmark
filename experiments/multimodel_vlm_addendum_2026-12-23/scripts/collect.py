#!/usr/bin/env python3
"""Collect worker outputs listed in runs.json: audit each transcript, validate the answer file,
stamp measured elapsed_sec + usage, and store under results/<run>/<suite>/<model_key>_b<N>.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from audit import audit
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
ROOM = Path("/tmp/claude-0/s/797606073521/scratchpad/blindroom")
runs = json.loads((WORK / "runs.json").read_text())
CATALOG_IDS = {f"C{i:03d}" for i in range(1, 101)}
ok = True
for r in runs:
    src = ROOM / r["run"] / "out" / r["suite"] / f"{r['file']}_b{r['batch']}.json"
    label = f"{r['run']}_{r['suite']}_{r['model_key']}_b{r['batch']}"
    if not src.exists():
        print(f"PENDING  {label}"); ok = False; continue
    a = audit(label, r["agent"])
    obj = json.loads(src.read_text(encoding="utf-8"))
    batch_items = json.loads((ROOM / r["run"] / r["suite"] / f"batch_{r['batch']}.json").read_text(encoding="utf-8"))
    qids = [it["qid"] for it in batch_items]
    ans = obj.get("answers", {})
    problems = []
    if set(ans) != set(qids): problems.append(f"qid mismatch missing={sorted(set(qids)-set(ans))} extra={sorted(set(ans)-set(qids))}")
    for it in batch_items:
        p = ans.get(it["qid"], {})
        valid = it["candidates"] if "candidates" in it else CATALOG_IDS
        if str(p.get("best", "")).strip().upper() not in valid: problems.append(f"{it['qid']} bad choice {p.get('best')}")
        if not isinstance(p.get("in_catalog"), bool): problems.append(f"{it['qid']} in_catalog not bool")
        try:
            c = float(p.get("confidence")); assert 0.0 <= c <= 1.0
        except Exception: problems.append(f"{it['qid']} bad confidence {p.get('confidence')}")
    expected_model = {"claude-fable-5-2": "claude-fable-5-2"}.get(r["model_key"], r.get("expect_model"))
    served = list(a["models"])
    if expected_model and served != [expected_model]: problems.append(f"served model {served} != {expected_model}")
    if a["bad_reads"]: problems.append(f"out-of-scope reads {a['bad_reads']}")
    if a["n_unique_sheets"] < len(qids): problems.append(f"sheets read {a['n_unique_sheets']} != {len(qids)}")
    extra_tools = [t for t in a["other_tools"] if not t[0].endswith("SubagentHandback")]
    if extra_tools: problems.append(f"other tools {extra_tools}")
    out = {"model": r["model_key"], "served_model": served, "batch": r["batch"], "elapsed_sec": a["elapsed_sec"],
           "usage": a["usage"], "answers": {q: ans[q] for q in qids if q in ans}}
    dst = WORK / "results" / r["run"] / r["suite"]; dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{r['model_key']}_b{r['batch']}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    u = a["usage"]
    print(f"{'OK ' if not problems else 'BAD'}      {label:48s} served={served} {a['elapsed_sec']:6.1f}s calls={u['api_calls']} out={u['output']} think={u['thinking']} cw={u['cache_write']} cr={u['cache_read']} {problems if problems else ''}")
    ok = ok and not problems
print("ALL OK" if ok else "INCOMPLETE/PROBLEMS")
