#!/usr/bin/env python3
"""Download and build the 100-catalog x 100-eval (+20 unknown + 3-view catalog) Gunpla benchmark dataset."""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from rembg import remove, new_session

sys.path.insert(0, str(Path(__file__).parent))
from backgrounds import composite_in_the_wild

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
WEB_ASSETS = ROOT / "docs" / "assets"

EXCLUDE_CAP_KEYWORDS = [
    "比較", "並べ", "一緒", "タバコ", "サイズ", "手首", "ランナー", "シール",
    "説明書", "パッケージ", "ボックス", "箱", "ベース", "スタンドのみ", "付属品",
    "ポリキャップ", "内部フレーム", "フレームのみ", "コックピット", "パイロット",
    "発光", "LED", "旧版", "HGUCと", "MGと", "RGと", "Ver.1", "Ver.2.0と",
    "前作", "他キット", "グループ", "集合",
]

POSE_PREF_KEYWORDS = [
    "ポーズ", "アクション", "ライフル", "サーベル", "射撃", "斬", "飛行",
    "抜刀", "構え", "シールド", "バズーカ", "ファンネル", "キャノン", "剣",
]

CLOSEUP_PREF_KEYWORDS = [
    "アップ", "各部", "頭部", "上半身", "胸部", "ディテール", "顔", "胴体",
]


def clean_dalong_watermark(img: Image.Image) -> Image.Image:
    """Cleanly remove top-right Dalong.net studio corner watermark to prevent shortcutting."""
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape
    box_h = min(32, h // 10)
    box_w = min(135, w // 3)
    if box_h < 10 or box_w < 40:
        return img
    ref_x0 = max(0, w - box_w - 45)
    ref_x1 = max(ref_x0 + 10, w - box_w - 5)
    ref_patch = arr[2:box_h, ref_x0:ref_x1]
    # Only replace if adjacent top border is uniform studio background
    if ref_patch.size > 0 and float(ref_patch.std()) < 28.0:
        med = np.median(ref_patch.reshape(-1, 3), axis=0).astype(np.uint8)
        corner = arr[0:box_h, w - box_w:w]
        # Replace pixels differing from bright studio background (text pixels)
        diff = np.abs(corner.astype(np.float32) - med.astype(np.float32)).max(axis=2)
        # Only mask if text is a small fraction of the corner (not part of the Gunpla!)
        if (diff > 28).mean() < 0.35:
            arr[0:box_h, w - box_w:w] = med
    return Image.fromarray(arr)


def download_image(url: str) -> Image.Image:
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GunplaResearch/1.0)"})
            raw = urllib.request.urlopen(req, timeout=25).read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.width < 120 or img.height < 120:
                raise ValueError(f"Image too small: {img.size}")
            return img
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise last_err


def is_excluded(photo: dict) -> bool:
    cap = photo.get("caption", "")
    return any(k in cap for k in EXCLUDE_CAP_KEYWORDS)


def select_photos(entry: dict) -> dict:
    """Deterministically select non-overlapping catalog (v1, v2, v3) and eval photo URLs."""
    photos = entry["photos"]
    n = len(photos)
    # Detect if photo 0 is cigarette box size comparison
    start_idx = 0
    if n > 6 and ("タバコ" in photos[0].get("caption", "") or "サイズ" in photos[0].get("caption", "") or photos[0]["rel"].endswith("_01.jpg")):
        start_idx = 1

    # Catalog views: front standing, back standing, diagonal/3-4 standing
    v1_idx = min(start_idx, n - 1)
    v2_idx = min(start_idx + 1, n - 1)
    v3_idx = min(start_idx + 2, n - 1)
    used = {v1_idx, v2_idx, v3_idx}

    tier = entry["eval_tier"]
    # Candidate pool strictly after turnaround (index >= start_idx + 6)
    min_eval = min(start_idx + 6, n - 1)
    pool = [i for i in range(min_eval, n) if i not in used and not is_excluded(photos[i])]
    if not pool:
        pool = [i for i in range(min_eval, n) if i not in used]
    if not pool:
        pool = [i for i in range(n) if i not in used]

    eval_idx = pool[-1]
    if tier == "T2_closeup":
        # Prefer explicit close-up captions ("各部アップ (1/4)") usually early in pool
        cu = [i for i in pool if any(k in photos[i].get("caption", "") for k in CLOSEUP_PREF_KEYWORDS)]
        if cu:
            eval_idx = cu[0]
        else:
            # Dalong consistently puts upper-body / head close-up right after the 6 turnaround shots
            eval_idx = pool[0]
    elif tier == "T1_pose":
        # Prefer explicit action pose captions in latter half of gallery (avoiding last 3 comparison shots)
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        if pose:
            eval_idx = pose[len(pose) // 2]
        else:
            eval_idx = late_pool[int(len(late_pool) * 0.72)]
    elif tier == "T3_wild_bg":
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        if pose:
            eval_idx = pose[-1]
        else:
            eval_idx = late_pool[int(len(late_pool) * 0.65)]
    elif tier == "T4_hard_deg":
        # Prefer rear/steep action pose or late dynamic pose
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        if len(pose) >= 2:
            eval_idx = pose[-2]
        elif pose:
            eval_idx = pose[0]
        else:
            eval_idx = late_pool[int(len(late_pool) * 0.55)]
    else:  # UNKNOWN
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        eval_idx = late_pool[int(len(late_pool) * 0.65)]

    return {
        "v1": photos[v1_idx],
        "v2": photos[v2_idx],
        "v3": photos[v3_idx],
        "eval": photos[eval_idx],
    }


def save_web_thumb(img: Image.Image, path: Path, max_side: int = 340, quality: int = 82):
    im = img.copy()
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="JPEG", quality=quality, optimize=True)


def main():
    manifest = json.loads((ROOT / "scripts" / "dataset_manifest_raw.json").read_text())
    cat_entries = manifest["catalog"]
    unk_entries = manifest["unknown"]
    assert len(cat_entries) == 100, f"Expected 100 catalog kits, got {len(cat_entries)}"
    assert len(unk_entries) == 20, f"Expected 20 unknown kits, got {len(unk_entries)}"

    for sub in ["catalog_v1", "catalog_v2", "catalog_v3", "eval_raw", "eval_final", "unknown_final"]:
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
    for sub in ["catalog", "eval", "unknown"]:
        (WEB_ASSETS / sub).mkdir(parents=True, exist_ok=True)

    # Step 1: Download all required images politely (max 3 workers)
    jobs = []
    selections = {}
    for e in cat_entries:
        sel = select_photos(e)
        selections[e["id"]] = sel
        jobs.append((e["id"], "v1", sel["v1"]["url"], DATA_DIR / "catalog_v1" / f"{e['id']}.jpg"))
        jobs.append((e["id"], "v2", sel["v2"]["url"], DATA_DIR / "catalog_v2" / f"{e['id']}.jpg"))
        jobs.append((e["id"], "v3", sel["v3"]["url"], DATA_DIR / "catalog_v3" / f"{e['id']}.jpg"))
        jobs.append((e["id"], "eval_raw", sel["eval"]["url"], DATA_DIR / "eval_raw" / f"{e['id']}.jpg"))

    for e in unk_entries:
        sel = select_photos(e)
        selections[e["id"]] = sel
        jobs.append((e["id"], "unk_raw", sel["eval"]["url"], DATA_DIR / "eval_raw" / f"{e['id']}.jpg"))

    todo = [j for j in jobs if not j[3].exists()]
    print(f"Total image files: {len(jobs)}, To download: {len(todo)}")

    def dl_worker(job):
        kid, role, url, dst = job
        time.sleep(0.08)
        img = download_image(url)
        img = clean_dalong_watermark(img)
        img.save(dst, format="JPEG", quality=92)
        return kid, role, img.size

    failed = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl_worker, j): j for j in todo}
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                fut.result()
            except Exception as exc:
                failed.append((futs[fut][0], futs[fut][1], futs[fut][2], str(exc)))
            if done % 50 == 0 or done == len(todo):
                print(f"Downloaded {done}/{len(todo)} (failed: {len(failed)})")

    if failed:
        print("FAILED DOWNLOADS:", failed[:10])
        raise SystemExit(1)

    # Step 2: Build final evaluation images (T1/T2 clean real photos, T3/T4 + half of unknowns composited in-the-wild)
    print("Loading IS-Net rembg session for realistic in-the-wild query synthesis...")
    session = new_session("isnet-general-use")

    final_catalog_meta = []
    for idx, e in enumerate(cat_entries):
        kid = e["id"]
        tier = e["eval_tier"]
        cat_img = Image.open(DATA_DIR / "catalog_v1" / f"{kid}.jpg").convert("RGB")
        save_web_thumb(cat_img, WEB_ASSETS / "catalog" / f"{kid}.jpg")

        raw_eval = Image.open(DATA_DIR / "eval_raw" / f"{kid}.jpg").convert("RGB")
        eval_dst = DATA_DIR / "eval_final" / f"{kid}.jpg"
        synth_meta = None

        if tier in ("T3_wild_bg", "T4_hard_deg"):
            hard = (tier == "T4_hard_deg")
            if eval_dst.exists() and (WEB_ASSETS / "eval" / f"{kid}.jpg").exists():
                synth_meta = {"bg_type": "real_photo_or_mat", "hard_mode": hard}
            else:
                fg_rgba = remove(raw_eval, session=session)
                comp, synth_meta = composite_in_the_wild(fg_rgba, seed=1000 + idx * 17, hard_mode=hard)
                comp.save(eval_dst, format="JPEG", quality=78 if hard else 86)
                save_web_thumb(comp, WEB_ASSETS / "eval" / f"{kid}.jpg")
        else:
            if not eval_dst.exists():
                raw_eval.save(eval_dst, format="JPEG", quality=90)
            if not (WEB_ASSETS / "eval" / f"{kid}.jpg").exists():
                save_web_thumb(raw_eval, WEB_ASSETS / "eval" / f"{kid}.jpg")

        if (idx + 1) % 20 == 0:
            print(f"Processed final eval {idx+1}/100")

        final_catalog_meta.append({
            "id": kid,
            "name": e["name"],
            "grade": e["grade"],
            "series": e["series"],
            "group": e["group"],
            "is_hard_group": e["group"] != "UNIQUE",
            "eval_tier": tier,
            "page_url": e["page_url"],
            "catalog_src": selections[kid]["v1"]["url"],
            "eval_src": selections[kid]["eval"]["url"],
            "eval_caption": selections[kid]["eval"].get("caption", ""),
            "synth_meta": synth_meta,
        })

    final_unknown_meta = []
    for idx, e in enumerate(unk_entries):
        kid = e["id"]
        raw_unk = Image.open(DATA_DIR / "eval_raw" / f"{kid}.jpg").convert("RGB")
        unk_dst = DATA_DIR / "unknown_final" / f"{kid}.jpg"
        synth_meta = None
        if idx >= 10:  # Half clean, half in-the-wild
            if unk_dst.exists() and (WEB_ASSETS / "unknown" / f"{kid}.jpg").exists():
                synth_meta = {"bg_type": "real_photo_or_mat", "hard_mode": False}
            else:
                fg_rgba = remove(raw_unk, session=session)
                comp, synth_meta = composite_in_the_wild(fg_rgba, seed=5000 + idx * 23, hard_mode=False)
                comp.save(unk_dst, format="JPEG", quality=85)
                save_web_thumb(comp, WEB_ASSETS / "unknown" / f"{kid}.jpg")
        else:
            if not unk_dst.exists():
                raw_unk.save(unk_dst, format="JPEG", quality=90)
            if not (WEB_ASSETS / "unknown" / f"{kid}.jpg").exists():
                save_web_thumb(raw_unk, WEB_ASSETS / "unknown" / f"{kid}.jpg")

        final_unknown_meta.append({
            "id": kid,
            "name": e["name"],
            "grade": e["grade"],
            "series": e["series"],
            "difficulty": e["group"],
            "page_url": e["page_url"],
            "eval_src": selections[kid]["eval"]["url"],
            "synth_meta": synth_meta,
        })

    out_meta = {
        "catalog": final_catalog_meta,
        "unknown": final_unknown_meta,
    }
    (DATA_DIR / "dataset_meta.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2))
    print("Dataset build COMPLETE! Saved dataset_meta.json and all images.")


if __name__ == "__main__":
    main()
