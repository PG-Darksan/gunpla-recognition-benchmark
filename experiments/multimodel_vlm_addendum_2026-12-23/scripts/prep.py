#!/usr/bin/env python3
"""Re-run the benchmark's own sheet/keys builder with paths pointed at this session.
No logic is changed: we import scripts/prepare_multimodel_eval.py and override its path constants."""
import importlib.util, json, sys
from pathlib import Path

REPO = Path("/home/user/gunpla-recognition-benchmark")
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
spec = importlib.util.spec_from_file_location("prep_orig", REPO / "scripts" / "prepare_multimodel_eval.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.REPO_ROOT = REPO
m.ASSETS = REPO / "docs" / "assets"
m.SCRIPTS = REPO / "scripts"
m.BENCH_JSON = REPO / "docs" / "data" / "benchmark_data.json"
m.CACHE_DIR = WORK / "dalong_cache"
m.SCRATCH = WORK
m.PUB_DIR = WORK / "blind_input"
m.RES_DIR = WORK / "results"
m.KEY_DIR = WORK / "secret_keys"

which = sys.argv[1] if len(sys.argv) > 1 else "all"
bench = json.loads(m.BENCH_JSON.read_text(encoding="utf-8"))
if which in ("download", "all"):
    manifest = json.loads((m.SCRIPTS / "dataset_manifest_raw.json").read_text(encoding="utf-8"))
    m.download_dalong_assets(manifest)
if which in ("model", "all"):
    m.build_model_id_suite(bench)
if which in ("parts", "all"):
    m.build_parts_id_suite(bench)
