#!/usr/bin/env python3
"""Ablation inputs: NO retrieval candidates and NO catalog images.
Each question is the query photo alone (same pixels as the left pane of the official sheet);
the worker picks from the text list of all 100 registered product names."""
import json, random
from pathlib import Path
from PIL import Image
REPO = Path("/home/user/gunpla-recognition-benchmark")
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
ASSETS = REPO / "docs" / "assets"; CACHE = WORK / "dalong_cache"
PUB = WORK / "blind_input_zeroshot" / "zeroshot"; KEYS = WORK / "secret_keys_zeroshot"
(PUB / "queries").mkdir(parents=True, exist_ok=True); KEYS.mkdir(exist_ok=True)
bench = json.loads((REPO / "docs/data/benchmark_data.json").read_text(encoding="utf-8"))
kits, unknowns = bench["kits"], bench["unknowns"]
items = []
for k in kits:
    hi = CACHE / "eval_hi" / f"{k['id']}.jpg"
    qp = hi if (k["eval_tier"] in ("T1_pose", "T2_closeup") and hi.exists()) else ASSETS / "eval" / f"{k['id']}.jpg"
    items.append({"kind": "known", "true_id": k["id"], "name": k["name"], "grade": k["grade"], "group": k["group"],
                  "is_hard_group": k["is_hard_group"], "eval_tier": k["eval_tier"], "q": qp})
for i, u in enumerate(unknowns):
    hi = CACHE / "unk_hi" / f"{u['id']}.jpg"
    qp = hi if (i < 10 and hi.exists()) else ASSETS / "unknown" / f"{u['id']}.jpg"
    items.append({"kind": "unknown", "true_id": u["id"], "name": u["name"], "grade": u["grade"],
                  "difficulty": u["difficulty"], "closest_cat_id": u["closest_cat_id"], "q": qp})
rng = random.Random(20261223); rng.shuffle(items)
# catalog list with neutral ids in shuffled order (so list position carries no information)
cat = list(kits); rng.shuffle(cat)
cat_ids = {k["id"]: f"C{i+1:03d}" for i, k in enumerate(cat)}
catalog = {cat_ids[k["id"]]: f"{k['name']} [{k['grade']}]" for k in cat}
(PUB / "catalog_100.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
keys = {}; batches = [[] for _ in range(4)]
for idx, it in enumerate(items):
    qid = f"Z{idx+1:03d}"
    im = Image.open(it["q"]).convert("RGB"); im.thumbnail((500, 720), Image.LANCZOS)   # same fit as official sheet
    out = PUB / "queries" / f"{qid}.jpg"; im.save(out, format="JPEG", quality=92)
    batches[idx // 30].append({"qid": qid, "image": str(out)})
    keys[qid] = {**{k: v for k, v in it.items() if k != "q"}, "gt_cid": cat_ids.get(it["true_id"]), "batch": idx // 30 + 1}
for b, its in enumerate(batches, 1):
    (PUB / f"batch_{b}.json").write_text(json.dumps(its, ensure_ascii=False, indent=1), encoding="utf-8")
(KEYS / "zeroshot_keys.json").write_text(json.dumps({"cid_to_kid": {v: k for k, v in cat_ids.items()}, "keys": keys}, ensure_ascii=False, indent=1), encoding="utf-8")
print("zeroshot:", len(items), "queries;", len(catalog), "catalog names")
