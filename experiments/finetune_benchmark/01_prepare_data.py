#!/usr/bin/env python3
"""
Step 1: Prepare strict zero-leak training datasets for SigLIP & DINOv2 fine-tuning benchmarks.

Builds two non-overlapping training pools under /home/antigravity/ft_data/:
  1. in_catalog_train: Up to 8 non-eval views per kit for the 100 catalog kits
     (strictly excludes eval_idx and its +/-1 neighbors & eval URL).
     Also records v1/v2/v3 catalog views for 3-view comparison.
  2. disjoint_train: 60 completely separate Gunpla kits from dalong_index.json
     (0 overlap with the 100 catalog kits or 20 unknown kits), 6 views per kit (~360 imgs).
     Tests pure domain-adaptation generalization to UNSEEN Gunpla kits!

Evaluation images remain 100% identical to the official benchmark:
  - Catalog (1-view): docs/assets/catalog/K001.jpg .. K100.jpg
  - Queries (known):  docs/assets/eval/K001.jpg .. K100.jpg
  - Queries (unknown): docs/assets/unknown/U001.jpg .. U020.jpg
"""
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = REPO_ROOT / "scripts" / "dataset_manifest_raw.json"
DALONG_INDEX_PATH = REPO_ROOT / "scripts" / "dalong_index.json"
BENCH_JSON_PATH = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
OUT_ROOT = Path("/home/antigravity/ft_data")
META_DIR = Path(__file__).resolve().parent / "meta"
META_DIR.mkdir(parents=True, exist_ok=True)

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


def is_excluded(photo: dict) -> bool:
    cap = photo.get("caption", "")
    return any(k in cap for k in EXCLUDE_CAP_KEYWORDS)


def clean_dalong_watermark(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape
    box_h = min(32, h // 10)
    box_w = min(135, w // 3)
    if box_h < 10 or box_w < 40:
        return img
    ref_x0 = max(0, w - box_w - 45)
    ref_x1 = max(ref_x0 + 10, w - box_w - 5)
    ref_patch = arr[2:box_h, ref_x0:ref_x1]
    if ref_patch.size > 0 and float(ref_patch.std()) < 28.0:
        med = np.median(ref_patch.reshape(-1, 3), axis=0).astype(np.uint8)
        corner = arr[0:box_h, w - box_w:w]
        diff = np.abs(corner.astype(np.float32) - med.astype(np.float32)).max(axis=2)
        if (diff > 28).mean() < 0.35:
            arr[0:box_h, w - box_w:w] = med
    return Image.fromarray(arr)


def download_image(url: str) -> Image.Image:
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; GunplaResearch/1.0)"})
            raw = urllib.request.urlopen(req, timeout=20).read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.width < 100 or img.height < 100:
                raise ValueError(f"Too small: {img.size}")
            return img
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise last_err


def select_photos_indices(entry: dict) -> dict:
    """Exact mirror of scripts/build_dataset.py::select_photos returning indices."""
    photos = entry["photos"]
    n = len(photos)
    start_idx = 0
    if n > 6 and (
        "タバコ" in photos[0].get("caption", "")
        or "サイズ" in photos[0].get("caption", "")
        or photos[0]["rel"].endswith("_01.jpg")
    ):
        start_idx = 1

    v1_idx = min(start_idx, n - 1)
    v2_idx = min(start_idx + 1, n - 1)
    v3_idx = min(start_idx + 2, n - 1)
    used = {v1_idx, v2_idx, v3_idx}

    tier = entry["eval_tier"]
    min_eval = min(start_idx + 6, n - 1)
    pool = [i for i in range(min_eval, n) if i not in used and not is_excluded(photos[i])]
    if not pool:
        pool = [i for i in range(min_eval, n) if i not in used]
    if not pool:
        pool = [i for i in range(n) if i not in used]

    eval_idx = pool[-1]
    if tier == "T2_closeup":
        cu = [i for i in pool if any(k in photos[i].get("caption", "") for k in CLOSEUP_PREF_KEYWORDS)]
        eval_idx = cu[0] if cu else pool[0]
    elif tier == "T1_pose":
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        eval_idx = pose[len(pose) // 2] if pose else late_pool[int(len(late_pool) * 0.72)]
    elif tier == "T3_wild_bg":
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        eval_idx = pose[-1] if pose else late_pool[int(len(late_pool) * 0.65)]
    elif tier == "T4_hard_deg":
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        pose = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        if len(pose) >= 2:
            eval_idx = pose[-2]
        elif pose:
            eval_idx = pose[0]
        else:
            eval_idx = late_pool[int(len(late_pool) * 0.55)]
    else:
        safe_end = max(min_eval + 1, n - 3)
        late_pool = [i for i in pool if i < safe_end] or pool
        eval_idx = late_pool[int(len(late_pool) * 0.65)]

    return {
        "start_idx": start_idx,
        "v1_idx": v1_idx,
        "v2_idx": v2_idx,
        "v3_idx": v3_idx,
        "eval_idx": eval_idx,
        "eval_url": photos[eval_idx]["url"],
    }


def pick_incatalog_train_photos(entry: dict, max_views: int = 8) -> tuple[list[dict], dict]:
    """Select up to `max_views` strictly non-eval photos (v1,v2,v3 + diverse other views)."""
    photos = entry["photos"]
    n = len(photos)
    sel = select_photos_indices(entry)
    eval_idx = sel["eval_idx"]
    eval_url = sel["eval_url"]

    # Exclude eval_idx and its immediate +/-1 sequence neighbors to avoid near-duplicate burst frames
    forbidden_idx = {eval_idx - 1, eval_idx, eval_idx + 1}

    chosen = []
    chosen_urls = set()

    # Always include v1, v2, v3 (standing turnaround) if not forbidden
    for tag, idx in [("v1", sel["v1_idx"]), ("v2", sel["v2_idx"]), ("v3", sel["v3_idx"])]:
        p = photos[idx]
        if idx != eval_idx and p["url"] != eval_url and p["url"] not in chosen_urls:
            chosen.append({"role": tag, "idx": idx, "url": p["url"], "caption": p.get("caption", "")})
            chosen_urls.add(p["url"])

    # Candidate pool for remaining views (prefer clean pose/turnaround photos, avoid excluded & forbidden)
    safe_end = max(sel["start_idx"] + 4, n - 2)
    cands = [
        i for i in range(sel["start_idx"], safe_end)
        if i not in forbidden_idx
        and photos[i]["url"] != eval_url
        and photos[i]["url"] not in chosen_urls
        and not is_excluded(photos[i])
    ]
    if len(cands) < max_views - len(chosen):
        # Relax neighbor guard (still strictly excluding eval_idx and eval_url)
        extra = [
            i for i in range(sel["start_idx"], n)
            if i != eval_idx
            and photos[i]["url"] != eval_url
            and photos[i]["url"] not in chosen_urls
            and i not in cands
            and not is_excluded(photos[i])
        ]
        cands.extend(extra)

    need = max_views - len(chosen)
    if cands and need > 0:
        if len(cands) <= need:
            picked_idxs = cands
        else:
            # Uniformly spread across the gallery to cover turnaround + closeups + diverse poses
            lin = np.linspace(0, len(cands) - 1, need).round().astype(int)
            picked_idxs = []
            seen_i = set()
            for li in lin:
                ci = cands[int(li)]
                if ci not in seen_i:
                    picked_idxs.append(ci)
                    seen_i.add(ci)
        for k, idx in enumerate(picked_idxs, start=1):
            p = photos[idx]
            assert p["url"] != eval_url, f"LEAK DETECTED for {entry['id']}!"
            chosen.append({"role": f"extra{k}", "idx": idx, "url": p["url"], "caption": p.get("caption", "")})
            chosen_urls.add(p["url"])

    return chosen, sel


def fetch_review_photos(page_url: str, base_dir_url: str) -> list[dict]:
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0 (compatible; GunplaResearch/1.0)"})
            html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
            items = []
            seen = set()
            for m in re.finditer(r'href="(p/[^"]+\.(?:jpg|JPG|jpeg))"(?:[^>]*data-caption="([^"]*)")?', html):
                rel = m.group(1)
                cap = m.group(2) or ""
                if rel not in seen:
                    seen.add(rel)
                    items.append({"rel": rel, "url": f"{base_dir_url}{rel}", "caption": cap})
            if len(items) < 6:
                for m in re.finditer(r'src="(p/[^"]+\.(?:jpg|JPG|jpeg))"', html):
                    rel = m.group(1)
                    if rel not in seen:
                        seen.add(rel)
                        items.append({"rel": rel, "url": f"{base_dir_url}{rel}", "caption": ""})
            return items
        except Exception as e:
            last_err = e
            time.sleep(1.0 * (attempt + 1))
    raise last_err


def build_disjoint_manifest(used_slugs: set[str], used_page_urls: set[str], target_kits: int = 60, views_per_kit: int = 6) -> list[dict]:
    """Select `target_kits` disjoint Gunpla kits from dalong_index.json (HG/RG/MG) with 0 overlap."""
    cache_file = META_DIR / "disjoint_manifest.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text())
        if len(data) >= target_kits:
            print(f"[Disjoint] Loaded cached disjoint_manifest.json ({len(data)} kits)")
            return data[:target_kits]

    di = json.loads(DALONG_INDEX_PATH.read_text())
    # Modern high-quality kits (newer indices have richer photos & cleaner reviews)
    # Pick evenly across HG (30), MG (20), RG (10)
    quotas = [("HG", 32), ("MG", 22), ("RG", 12)]
    candidates = []
    for cat, q in quotas:
        items = di.get(cat, [])
        # Filter out benchmark slugs and special/non-standard pages
        filtered = []
        for it in items:
            href = it["href"]
            slug = href.split("/")[0]
            page_url = it["base"] + href
            if slug in used_slugs or page_url in used_page_urls:
                continue
            # Prefer modern kits (standard slug patterns like h100..h260, m100..m230, rg05..rg42)
            if cat == "HG" and not re.match(r"^(h\d{3}|wmh\d{2})$", slug):
                continue
            if cat == "MG" and not re.match(r"^m\d{3}$", slug):
                continue
            if cat == "RG" and not re.match(r"^rg\d{2}$", slug):
                continue
            filtered.append((cat, slug, it["name"], page_url, it["base"] + slug + "/"))
        # Pick evenly spaced from the newer half so kits have >= 20 photos
        if filtered:
            pool = filtered[len(filtered) // 3:] if len(filtered) > q * 2 else filtered
            idxs = np.linspace(0, len(pool) - 1, min(len(pool), q + 8)).round().astype(int)
            seen = set()
            for i in idxs:
                if int(i) not in seen:
                    seen.add(int(i))
                    candidates.append(pool[int(i)])

    print(f"[Disjoint] Fetching photo lists for {len(candidates)} candidate disjoint kits...")
    kits = []

    def fetch_one(cand):
        cat, slug, name, page_url, base_dir = cand
        time.sleep(0.12)
        photos = fetch_review_photos(page_url, base_dir)
        return cat, slug, name, page_url, photos

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, c) for c in candidates]
        for fut in as_completed(futs):
            try:
                cat, slug, name, page_url, photos = fut.result()
            except Exception:
                continue
            if len(photos) < 12:
                continue
            n = len(photos)
            start_idx = 1 if ("タバコ" in photos[0].get("caption", "") or "サイズ" in photos[0].get("caption", "") or photos[0]["rel"].endswith("_01.jpg")) else 0
            valid = [i for i in range(start_idx, max(start_idx + 6, n - 2)) if not is_excluded(photos[i])]
            if len(valid) < views_per_kit:
                continue
            # Pick v1, v2, v3 + 3 spread action/detail views
            picked = []
            for j in range(min(3, len(valid))):
                picked.append(valid[j])
            rest = [i for i in valid[3:] if i >= start_idx + 5] or valid[3:]
            need = views_per_kit - len(picked)
            if rest and need > 0:
                lin = np.linspace(0, len(rest) - 1, min(need, len(rest))).round().astype(int)
                for li in lin:
                    idx = rest[int(li)]
                    if idx not in picked:
                        picked.append(idx)
            if len(picked) < 4:
                continue
            kits.append({
                "slug": slug,
                "dalong_cat": cat,
                "name": name,
                "page_url": page_url,
                "views": [{"role": f"d{k+1}", "idx": idx, "url": photos[idx]["url"], "caption": photos[idx].get("caption", "")} for k, idx in enumerate(picked[:views_per_kit])],
            })

    # Sort deterministically by (cat, slug) and cap at target_kits
    kits.sort(key=lambda x: (x["dalong_cat"], x["slug"]))
    # Keep balanced across HG/MG/RG
    selected = []
    by_cat = {"HG": [], "MG": [], "RG": []}
    for k in kits:
        by_cat.setdefault(k["dalong_cat"], []).append(k)
    for cat, lim in [("HG", 30), ("MG", 20), ("RG", 10)]:
        selected.extend(by_cat[cat][:lim])
    # Top up if any category was slightly short
    if len(selected) < target_kits:
        sel_slugs = {x["slug"] for x in selected}
        for k in kits:
            if k["slug"] not in sel_slugs:
                selected.append(k)
                sel_slugs.add(k["slug"])
            if len(selected) >= target_kits:
                break

    for idx, k in enumerate(selected, start=1):
        k["id"] = f"D{idx:03d}"
        assert k["slug"] not in used_slugs, f"Disjoint slug leak: {k['slug']}"
        assert k["page_url"] not in used_page_urls, f"Disjoint URL leak: {k['page_url']}"

    cache_file.write_text(json.dumps(selected, ensure_ascii=False, indent=2))
    print(f"[Disjoint] Saved {len(selected)} disjoint kits to {cache_file}")
    return selected


def download_batch(jobs: list[tuple[str, Path]], max_side: int = 512) -> int:
    todo = [(u, p) for (u, p) in jobs if not p.exists()]
    print(f"Download batch: total={len(jobs)}, missing={len(todo)}")
    if not todo:
        return 0

    def worker(job):
        url, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(0.05)
        img = download_image(url)
        img = clean_dalong_watermark(img)
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.save(dst, format="JPEG", quality=90, optimize=True)
        return str(dst)

    failed = 0
    done = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(worker, j): j for j in todo}
        for fut in as_completed(futs):
            done += 1
            try:
                fut.result()
            except Exception as e:
                failed += 1
                print(f"  WARN failed {futs[fut][0]}: {e}")
            if done % 100 == 0 or done == len(todo):
                print(f"  Progress: {done}/{len(todo)} (failed={failed})", flush=True)
    return failed


def main():
    manifest = json.loads(MANIFEST_PATH.read_text())
    cat_entries = manifest["catalog"]
    unk_entries = manifest["unknown"]

    # 1. Build in-catalog non-eval training list (up to 8 views/kit)
    incat_records = []
    incat_jobs = []
    eval_urls = set()

    for e in cat_entries:
        views, sel = pick_incatalog_train_photos(e, max_views=8)
        eval_urls.add(sel["eval_url"])
        rec_views = []
        for v in views:
            dst = OUT_ROOT / "in_catalog_train" / e["id"] / f"{v['role']}.jpg"
            incat_jobs.append((v["url"], dst))
            rec_views.append({**v, "local_path": str(dst)})
        incat_records.append({
            "id": e["id"],
            "slug": e["slug"],
            "name": e["name"],
            "grade": e["grade"],
            "series": e["series"],
            "group": e["group"],
            "is_hard_group": e["group"] != "UNIQUE",
            "eval_tier": e["eval_tier"],
            "eval_url_excluded": sel["eval_url"],
            "views": rec_views,
        })

    # Assert strict zero-leak against eval_urls
    for r in incat_records:
        for v in r["views"]:
            assert v["url"] not in eval_urls, f"CRITICAL LEAK: {v['url']} in eval_urls!"

    (META_DIR / "in_catalog_train.json").write_text(json.dumps(incat_records, ensure_ascii=False, indent=2))
    print(f"[In-Catalog] Prepared {len(incat_records)} kits, {len(incat_jobs)} non-eval views (0 eval overlap).")
    download_batch(incat_jobs, max_side=512)

    # 2. Build disjoint-kit training list (60 separate Gunpla kits x 6 views)
    used_slugs = {e["slug"] for e in cat_entries + unk_entries}
    used_pages = {e["page_url"] for e in cat_entries + unk_entries}
    disjoint_kits = build_disjoint_manifest(used_slugs, used_pages, target_kits=60, views_per_kit=6)

    disjoint_jobs = []
    for k in disjoint_kits:
        for v in k["views"]:
            dst = OUT_ROOT / "disjoint_train" / k["id"] / f"{v['role']}.jpg"
            disjoint_jobs.append((v["url"], dst))
            v["local_path"] = str(dst)

    (META_DIR / "disjoint_train.json").write_text(json.dumps(disjoint_kits, ensure_ascii=False, indent=2))
    print(f"[Disjoint] Prepared {len(disjoint_kits)} kits, {len(disjoint_jobs)} views (0 kit overlap).")
    download_batch(disjoint_jobs, max_side=512)

    # Final integrity count
    ic_ok = sum(1 for r in incat_records for v in r["views"] if Path(v["local_path"]).exists())
    dj_ok = sum(1 for k in disjoint_kits for v in k["views"] if Path(v["local_path"]).exists())
    print(f"\nDONE! Verified on disk: in_catalog={ic_ok}/{len(incat_jobs)}, disjoint={dj_ok}/{len(disjoint_jobs)}")


if __name__ == "__main__":
    main()
