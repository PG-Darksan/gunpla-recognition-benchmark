#!/usr/bin/env python3
"""Copy ONLY the blind inputs (sheets + answer-free batch JSON) into an isolated directory for workers.
Usage: make_blindroom.py <run_name> <suite> [src_dir]"""
import json, shutil, sys
from pathlib import Path
WORK = Path("/tmp/claude-0/s/797606073521/scratchpad/work")
ROOM = Path("/tmp/claude-0/s/797606073521/scratchpad/blindroom")
run, suite = sys.argv[1], sys.argv[2]
src = Path(sys.argv[3]) if len(sys.argv) > 3 else WORK / "blind_input" / suite
dst = ROOM / run / suite
(dst / "sheets").mkdir(parents=True, exist_ok=True)
(ROOM / run / "out" / suite).mkdir(parents=True, exist_ok=True)
n = 0
for b in range(1, 5):
    items = json.loads((src / f"batch_{b}.json").read_text(encoding="utf-8"))
    for it in items:
        name = Path(it["sheet"]).name
        shutil.copyfile(src / "sheets" / name, dst / "sheets" / name)
        it["sheet"] = str(dst / "sheets" / name)
        n += 1
    (dst / f"batch_{b}.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{run}/{suite}: {n} sheets copied to {dst}")
