#!/usr/bin/env python3
"""12/23 と同じ問題シートを作り直し、当時保存した候補一覧・正解キーと一致するかを確かめる。
シート作りは scripts/prepare_multimodel_eval.py をそのまま使い、パスだけ差し替える（画像は保存・公開しない）。
使い方: build_sheets.py <作業フォルダ> <報告JSON> [--allow-missing]"""
import hashlib, importlib.util, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD = REPO / "experiments" / "multimodel_vlm_addendum_2026-12-23"
work, report_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
allow_missing = "--allow-missing" in sys.argv
suites = json.loads((Path(__file__).parent / "config.json").read_text())["suites"]

spec = importlib.util.spec_from_file_location("prep_orig", REPO / "scripts" / "prepare_multimodel_eval.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.REPO_ROOT, m.ASSETS, m.SCRIPTS = REPO, REPO / "docs/assets", REPO / "scripts"
m.BENCH_JSON = REPO / "docs/data/benchmark_data.json"
m.CACHE_DIR, m.PUB_DIR, m.RES_DIR, m.KEY_DIR = work / "dalong_cache", work / "blind_input", work / "results", work / "secret_keys"
bench = json.loads(m.BENCH_JSON.read_text(encoding="utf-8"))
report = {}

def expected(manifest):
    out = []
    for e in manifest["catalog"]:
        out += [m.CACHE_DIR / f"catalog_{v}" / f"{e['id']}.jpg" for v in ("v1", "v2", "v3")]
        if e["eval_tier"] in ("T1_pose", "T2_closeup"): out.append(m.CACHE_DIR / "eval_hi" / f"{e['id']}.jpg")
    return out + [m.CACHE_DIR / "unk_hi" / f"{e['id']}.jpg" for e in manifest["unknown"][:10]]

def check(suite):
    same_batches = True
    for b in range(1, 5):
        new = json.loads((m.PUB_DIR / suite / f"batch_{b}.json").read_text(encoding="utf-8"))
        old = json.loads((OLD / "batches/blind_input" / suite / f"batch_{b}.json").read_text(encoding="utf-8"))
        cut = lambda xs: [(x["qid"], x["candidates"]) for x in xs]
        same_batches &= cut(new) == cut(old)
    new_k = json.loads((m.KEY_DIR / f"{suite}_keys.json").read_text(encoding="utf-8"))
    old_k = json.loads((OLD / "secret_keys" / f"{suite}_keys.json").read_text(encoding="utf-8"))
    sheets = sorted((m.PUB_DIR / suite / "sheets").glob("*.jpg"))
    return {"n_sheets": len(sheets), "candidates_identical_to_1223": same_batches, "keys_identical_to_1223": new_k == old_k,
            "sheet_sha256": {p.stem: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sheets}}

if "model_id" in suites:
    manifest = json.loads((m.SCRIPTS / "dataset_manifest_raw.json").read_text(encoding="utf-8"))
    want = expected(manifest)
    if not allow_missing:
        for _ in range(3):                       # 取得できていない画像だけを取り直す
            if all(p.exists() for p in want): break
            m.download_dalong_assets(manifest)
    missing = [str(p.relative_to(m.CACHE_DIR)) for p in want if not p.exists()]
    m.build_model_id_suite(bench)
    r = check("model_id"); r.update(n_source_images=len(want), missing_source_images=missing)
    r["ok"] = r["n_sheets"] == 120 and r["candidates_identical_to_1223"] and r["keys_identical_to_1223"] and (allow_missing or not missing)
    report["model_id"] = r
if "parts_id" in suites:
    m.build_parts_id_suite(bench)
    r = check("parts_id")
    r["ok"] = r["n_sheets"] == 100 and r["candidates_identical_to_1223"] and r["keys_identical_to_1223"]
    report["parts_id"] = r
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: {a: b for a, b in v.items() if a != "sheet_sha256"} for k, v in report.items()})
