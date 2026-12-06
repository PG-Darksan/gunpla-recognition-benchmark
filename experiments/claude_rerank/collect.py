#!/usr/bin/env python3
"""Pull answers + per-API-call usage out of Claude Code subagent transcripts.

Usage: python collect.py <transcript_dir> results/runs.json
runs.json: [{"config": "opus-low", "model": "opus", "effort": "low", "batch": 1, "agent_id": "..."}, ...]
Writes results/raw/<config>_b<batch>.json  (answers + usage; no images, no transcript text).
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from common import RESULTS


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def parse(path):
    calls, order, prev_user_ts, final_text = {}, [], None, None
    tool_ids, image_reads = set(), 0
    first_ts = None
    for line in path.read_text().splitlines():
        r = json.loads(line)
        t = r.get("timestamp")
        if t and first_ts is None:
            first_ts = t
        if r.get("type") == "user":
            prev_user_ts = t
        if r.get("type") != "assistant":
            continue
        m = r["message"]
        mid = m.get("id") or r.get("uuid")
        if mid not in calls:
            u = m.get("usage", {})
            calls[mid] = {
                "model": m.get("model"),
                "request_start": prev_user_ts, "response_end": t,
                "input_tokens": u.get("input_tokens", 0),
                "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
                "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
                "output_tokens": u.get("output_tokens", 0),
                "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
            }
            order.append(mid)
        calls[mid]["response_end"] = t  # a call is logged as several content-block records
        for c in m.get("content", []):
            if c.get("type") == "text" and c.get("text", "").strip():
                final_text = c["text"]
            elif c.get("type") == "tool_use" and c.get("name") == "SubagentHandback":
                final_text = c["input"].get("message", "")
            if c.get("type") == "tool_use" and c["id"] not in tool_ids:
                tool_ids.add(c["id"])
                image_reads += c.get("name") == "Read" and c["input"].get("file_path", "").endswith(".png")
    call_list = [calls[k] for k in order]
    for c in call_list:
        c["duration_ms"] = int((ts(c["response_end"]) - ts(c["request_start"])).total_seconds() * 1000)
    wall = int((ts(call_list[-1]["response_end"]) - ts(first_ts)).total_seconds() * 1000)
    return call_list, final_text, wall, image_reads


def family(model_id):
    """Map the served model to its Claude Code alias (opus / sonnet / haiku); only the alias is stored."""
    for f in ("opus", "sonnet", "haiku"):
        if f in (model_id or ""):
            return f
    return "unknown"


def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0))


def main():
    tdir, runs_file = Path(sys.argv[1]), Path(sys.argv[2])
    out = RESULTS / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for run in json.loads(runs_file.read_text()):
        p = tdir / f"agent-{run['agent_id']}.jsonl"
        calls, text, wall, image_reads = parse(p)
        for c in calls:
            c["model"] = family(c["model"])
        served = {c["model"] for c in calls}
        assert served == {run["model"]}, (run, served)  # every call was served by the requested family
        rec = {k: run[k] for k in ("config", "model", "effort", "batch")}
        rec.update({"served_family": calls[-1]["model"], "wall_ms": wall, "image_reads": image_reads, "api_calls": calls,
                    "answers": extract_json(text)})
        (out / f"{run['config']}_b{run['batch']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
        print(run["config"], run["batch"], rec["served_family"], len(rec["answers"]), "answers", wall, "ms")


if __name__ == "__main__":
    main()
