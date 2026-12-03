#!/usr/bin/env python3
"""Rebuild the benchmark's data/ directory from the public sources.

* catalog v1..v6, T1/T2 eval photos and the 10 clean unknowns are re-downloaded from
  Dalong.net with the original deterministic photo selection (scripts/build_dataset.py).
  v4..v6 are the remaining three shots of Dalong's six-shot turnaround (indices
  start+3..start+5), which the original selection never uses as eval photos
  (eval pool starts at start+6).
* T3/T4 eval queries and the 10 composited unknowns were synthesised with background
  photos that are not in the repository, so the published 340px thumbnails under
  docs/assets/{eval,unknown} are used for those (the only public copy of those images).
"""
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image

from common import ASSETS, DATA, SCRIPTS
from build_dataset import clean_dalong_watermark, download_image, select_photos  # noqa: E402


# For these T1/T2 kits the committed photo-selection logic picks a different Dalong photo
# than the one in the published report (docs/assets/eval/*.jpg). The URLs below were found
# by matching every photo of the kit against the published thumbnail (mean abs diff < 4/255),
# so the rebuilt eval set is the one the published numbers were measured on.
EVAL_URL_OVERRIDES = {
    "K002": "https://www.dalong.net/reviews/hg/h21/p/h21_8.jpg",
    "K011": "https://www.dalong.net/reviews/mg/mg98/p/mg98_04.jpg",
    "K056": "https://www.dalong.net/reviews/hg/h22/p/h22_10.jpg",
    "K059": "https://www.dalong.net/reviews/hg/h07/p/h07_11.jpg",
    "K063": "https://www.dalong.net/reviews/hg/h20/p/h20_5.jpg",
    "K087": "https://www.dalong.net/reviews/hg/h162/p/h162_24.jpg",
}


def extra_views(entry):
    photos = entry["photos"]
    n = len(photos)
    start = 0
    if n > 6 and ("タバコ" in photos[0].get("caption", "") or "サイズ" in photos[0].get("caption", "")
                  or photos[0]["rel"].endswith("_01.jpg")):
        start = 1
    return {f"v{k + 1}": photos[min(start + k, n - 1)] for k in range(3, 6)}


def main():
    manifest = json.loads((SCRIPTS / "dataset_manifest_raw.json").read_text())
    cat, unk = manifest["catalog"], manifest["unknown"]
    jobs, sel_all = [], {}
    for e in cat:
        sel = select_photos(e)
        sel.update(extra_views(e))
        if e["id"] in EVAL_URL_OVERRIDES:
            sel["eval"] = {"url": EVAL_URL_OVERRIDES[e["id"]]}
        sel_all[e["id"]] = sel
        for v in ["v1", "v2", "v3", "v4", "v5", "v6"]:
            jobs.append((sel[v]["url"], DATA / f"catalog_{v}" / f"{e['id']}.jpg"))
        jobs.append((sel["eval"]["url"], DATA / "eval_raw" / f"{e['id']}.jpg"))
    for kid in EVAL_URL_OVERRIDES:  # re-fetch if an earlier run stored the non-published photo
        p = DATA / "eval_raw" / f"{kid}.jpg"
        if p.exists() and not (DATA / "eval_raw" / f".{kid}.override").exists():
            p.unlink()
    for i, e in enumerate(unk):
        sel = select_photos(e)
        sel_all[e["id"]] = sel
        jobs.append((sel["eval"]["url"], DATA / "eval_raw" / f"{e['id']}.jpg"))

    todo = [j for j in jobs if not j[1].exists()]
    print(f"{len(jobs)} files, {len(todo)} to download")

    def dl(job):
        url, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(0.1)
        img = clean_dalong_watermark(download_image(url))
        img.save(dst, format="JPEG", quality=92)

    failed = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001
                failed.append((futs[f][0], str(exc)))
            if k % 100 == 0:
                print(f"  {k}/{len(todo)} (failed {len(failed)})", flush=True)
    for kid in EVAL_URL_OVERRIDES:
        (DATA / "eval_raw" / f".{kid}.override").touch()
    if failed:
        raise SystemExit(f"failed downloads: {failed[:5]}")

    (DATA / "eval_final").mkdir(parents=True, exist_ok=True)
    (DATA / "unknown_final").mkdir(parents=True, exist_ok=True)
    cat_meta = []
    for e in cat:
        kid, tier = e["id"], e["eval_tier"]
        dst = DATA / "eval_final" / f"{kid}.jpg"
        if tier in ("T3_wild_bg", "T4_hard_deg"):
            shutil.copy(ASSETS / "eval" / f"{kid}.jpg", dst)
            src_kind = "published_thumbnail_340px"
        else:
            Image.open(DATA / "eval_raw" / f"{kid}.jpg").convert("RGB").save(dst, format="JPEG", quality=90)
            src_kind = "dalong_full_res"
        cat_meta.append({
            "id": kid, "name": e["name"], "grade": e["grade"], "series": e["series"], "group": e["group"],
            "is_hard_group": e["group"] != "UNIQUE", "eval_tier": tier, "page_url": e["page_url"],
            "eval_src": sel_all[kid]["eval"]["url"], "eval_source_kind": src_kind,
        })
    unk_meta = []
    for i, e in enumerate(unk):
        kid = e["id"]
        dst = DATA / "unknown_final" / f"{kid}.jpg"
        if i >= 10:
            shutil.copy(ASSETS / "unknown" / f"{kid}.jpg", dst)
        else:
            Image.open(DATA / "eval_raw" / f"{kid}.jpg").convert("RGB").save(dst, format="JPEG", quality=90)
        unk_meta.append({"id": kid, "name": e["name"], "grade": e["grade"], "series": e["series"],
                         "difficulty": e["group"], "page_url": e["page_url"]})
    (DATA / "dataset_meta.json").write_text(json.dumps({"catalog": cat_meta, "unknown": unk_meta},
                                                       ensure_ascii=False, indent=2))
    print("done")


if __name__ == "__main__":
    main()
