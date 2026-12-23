#!/usr/bin/env python3
"""Audit worker transcripts: serving model, every tool call + path, token usage, wall-clock.
Usage: audit.py <label>=<agentId> ...   (prints a compact table, writes audit/<label>.json)"""
import json, sys, collections
from pathlib import Path
from datetime import datetime
TASKS = Path("/tmp/claude-0/-home-user-gunpla-recognition-report/af8a53b6-2546-5e93-bb71-0f01930125e5/tasks")
OUT = Path("/tmp/claude-0/s/797606073521/scratchpad/work/audit"); OUT.mkdir(exist_ok=True)
def ts(s): return datetime.fromisoformat(s.replace("Z", "+00:00"))
def audit(label, aid):
    rows = [json.loads(l) for l in open(TASKS / f"{aid}.output") if l.strip()]
    models = collections.Counter(); tools = []; seen = set()
    u = collections.Counter(); t = []
    att = collections.Counter()
    for r in rows:
        if r.get("timestamp"): t.append(ts(r["timestamp"]))
        if r.get("type") == "attachment":
            att[r["attachment"].get("type")] += 1
        if r.get("type") != "assistant": continue
        m = r["message"]; models[m.get("model")] += 1
        for c in m.get("content", []):
            if c.get("type") == "tool_use":
                inp = c.get("input") or {}
                tools.append((c["name"], inp.get("file_path") or json.dumps(inp, ensure_ascii=False)[:120]))
        mid = m.get("id")
        if mid in seen: continue          # one usage record per API message
        seen.add(mid)
        us = m.get("usage", {})
        u["api_calls"] += 1
        u["input"] += us.get("input_tokens", 0)
        u["cache_write"] += us.get("cache_creation_input_tokens", 0)
        u["cache_read"] += us.get("cache_read_input_tokens", 0)
        u["output"] += us.get("output_tokens", 0)
        u["thinking"] += (us.get("output_tokens_details") or {}).get("thinking_tokens", 0)
    asst_t = [ts(r["timestamp"]) for r in rows if r.get("type") == "assistant" and r.get("timestamp")]
    first_user = min(ts(r["timestamp"]) for r in rows if r.get("type") == "user" and r.get("timestamp"))
    elapsed = (max(asst_t) - first_user).total_seconds()
    reads = [p for n, p in tools if n == "Read"]
    other = [(n, p) for n, p in tools if n not in ("Read", "Write")]
    allowed_prefix = "/tmp/claude-0/s/797606073521/scratchpad/blindroom/"
    bad_reads = [p for p in reads if not p.startswith(allowed_prefix) or "/out/" in p or "secret" in p]
    writes = [p for n, p in tools if n == "Write"]
    rec = {"label": label, "agent": aid, "models": dict(models), "elapsed_sec": round(elapsed, 1),
           "n_read": len(reads), "n_sheet_reads": sum(1 for p in reads if p.endswith(".jpg")),
           "n_unique_sheets": len({p for p in reads if p.endswith(".jpg")}),
           "bad_reads": bad_reads, "writes": writes, "other_tools": other, "usage": dict(u), "attachments": dict(att)}
    (OUT / f"{label}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec
if __name__ == "__main__":
    for a in sys.argv[1:]:
        label, aid = a.split("=")
        r = audit(label, aid); us = r["usage"]
        print(f"{label:22s} model={list(r['models'])} elapsed={r['elapsed_sec']:6.1f}s sheets={r['n_unique_sheets']} reads={r['n_read']} "
              f"bad_reads={len(r['bad_reads'])} other_tools={r['other_tools']} writes={len(r['writes'])} | "
              f"calls={us['api_calls']} in={us['input']} cw={us['cache_write']} cr={us['cache_read']} out={us['output']} think={us['thinking']} | att={r['attachments']}")
