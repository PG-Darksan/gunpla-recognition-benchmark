#!/usr/bin/env python3
"""Re-score the 9 archived models with the regenerated keys and diff against the published summary.json.
If every headline number matches, the regenerated keys are identical to the originals."""
import importlib.util, json
from pathlib import Path
REPO = Path("/home/user/gunpla-recognition-benchmark")
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
spec = importlib.util.spec_from_file_location("score_orig", REPO / "scripts" / "score_multimodel_eval.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.RES_DIR = REPO / "experiments" / "multimodel_vlm" / "raw"
m.KEY_DIR = WORK / "secret_keys"
bench = json.loads((REPO / "docs/data/benchmark_data.json").read_text())
kit_by_id = {k["id"]: k for k in bench["kits"]}
mk = json.loads((m.KEY_DIR / "model_id_keys.json").read_text())
pk = json.loads((m.KEY_DIR / "parts_id_keys.json").read_text())
pub = json.loads((REPO / "experiments/multimodel_vlm/summary.json").read_text())
pub_m = {r["key"]: r for r in pub["model_id_rows"]}
pub_p = {r["key"]: r for r in pub["parts_id_rows"]}
bad = 0
def strip(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False)
for key in m.MODEL_ORDER:
    a = m.score_model_id_run(key, mk, kit_by_id); b = pub_m[key]
    same_m = strip(a) == strip(b)
    c = m.score_parts_id_run(key, pk); d = pub_p[key]
    same_p = strip(c) == strip(d)
    print(f"{key:28s} model: {a['always']['top1']:5.1f} vs pub {b['always']['top1']:5.1f} identical={same_m} | parts: {c['always']['top1']:5.1f} vs pub {d['always']['top1']:5.1f} identical={same_p}")
    bad += (not same_m) + (not same_p)
print("MISMATCHES:", bad)
