#!/usr/bin/env python3
"""Robustness replication inputs: identical questions/candidate sets/images, but a different RNG seed
so question order AND candidate letter positions are re-drawn. Logic is the benchmark's own builder;
only the seed passed to random.Random is offset."""
import importlib.util, json, random, sys, types
from pathlib import Path
REPO = Path("/home/user/gunpla-recognition-benchmark")
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
OFFSET = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
TAG = sys.argv[2] if len(sys.argv) > 2 else "reshuffle"
spec = importlib.util.spec_from_file_location("prep_orig2", REPO / "scripts" / "prepare_multimodel_eval.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
shim = types.SimpleNamespace(Random=lambda seed: random.Random(seed + OFFSET))
m.random = shim
m.REPO_ROOT = REPO; m.ASSETS = REPO / "docs" / "assets"; m.SCRIPTS = REPO / "scripts"
m.BENCH_JSON = REPO / "docs" / "data" / "benchmark_data.json"
m.CACHE_DIR = WORK / "dalong_cache"; m.SCRATCH = WORK
m.PUB_DIR = WORK / f"blind_input_{TAG}"; m.RES_DIR = WORK / "results"; m.KEY_DIR = WORK / f"secret_keys_{TAG}"
bench = json.loads(m.BENCH_JSON.read_text(encoding="utf-8"))
m.build_model_id_suite(bench); m.build_parts_id_suite(bench)
# sanity: same multiset of (true_id, candidate set) as the official keys
for suite in ("model_id", "parts_id"):
    a = json.loads((WORK / "secret_keys" / f"{suite}_keys.json").read_text())
    b = json.loads((m.KEY_DIR / f"{suite}_keys.json").read_text())
    sa = sorted((v["true_id"], tuple(sorted(v["letter_map"].values()))) for v in a.values())
    sb = sorted((v["true_id"], tuple(sorted(v["letter_map"].values()))) for v in b.values())
    moved = sum(1 for v in b.values() for w in [next(x for x in a.values() if x["true_id"] == v["true_id"])] if v["gt_letter"] != w["gt_letter"])
    same_pos = sum(1 for q in a if a[q]["true_id"] == b[q]["true_id"])
    print(suite, "same question/candidate sets:", sa == sb, "| items whose correct letter changed:", moved, "/", len(a), "| same qid slot:", same_pos)
