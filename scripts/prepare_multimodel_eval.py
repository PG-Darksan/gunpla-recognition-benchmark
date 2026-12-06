#!/usr/bin/env python3
"""
Build zero-leakage blind contact sheets for the multi-model VLM re-benchmark:
  - Suite A (Model-ID): 120 blind sheets (100 known + 20 unknown, 3-view high-res catalog)
    Uses the EXACT same Step-7 candidate pool as experiments/claude_rerank/ (af_top3 U same-MS group,
    96% recall on known kits) plus matching inference-time candidate pool for 20 unknown kits.
  - Suite B (Parts-ID): 100 blind sheets (80 known + 20 unknown, full-res 260x260 runner crops)
    Uses P-Step-5 top-3 (90% recall) + 2 visually nearest runner parts (4-rot PIL cosine similarity,
    zero ground-truth leakage).

Zero external pip dependencies (Python 3.12 stdlib + Pillow only).
"""
import io
import json
import math
import random
import shutil
import string
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path("/home/antigravity/PG-Darksan/gunpla-recognition-benchmark")
ASSETS = REPO_ROOT / "docs" / "assets"
SCRIPTS = REPO_ROOT / "scripts"
BENCH_JSON = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
CACHE_DIR = Path("/tmp/gunpla_dalong_cache")

SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f6c59c44-1030-432c-9cff-f6a74007f576/scratch")
PUB_DIR = SCRATCH / "multimodel_eval" / "public"
RES_DIR = SCRATCH / "multimodel_eval" / "results"
KEY_DIR = SCRATCH / "secret_keys"

EVAL_URL_OVERRIDES = {
    "K002": "https://www.dalong.net/reviews/hg/h21/p/h21_8.jpg",
    "K011": "https://www.dalong.net/reviews/mg/mg98/p/mg98_04.jpg",
    "K056": "https://www.dalong.net/reviews/hg/h22/p/h22_10.jpg",
    "K059": "https://www.dalong.net/reviews/hg/h07/p/h07_11.jpg",
    "K063": "https://www.dalong.net/reviews/hg/h20/p/h20_5.jpg",
    "K087": "https://www.dalong.net/reviews/hg/h162/p/h162_24.jpg",
}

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


def select_photos(entry: dict) -> dict:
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
        po = [i for i in late_pool if any(k in photos[i].get("caption", "") for k in POSE_PREF_KEYWORDS)]
        eval_idx = po[-1] if po else late_pool[-1]
    else:
        eval_idx = pool[len(pool) // 2]
    return {
        "v1": photos[v1_idx],
        "v2": photos[v2_idx],
        "v3": photos[v3_idx],
        "eval": photos[eval_idx],
    }


def clean_dalong_watermark_pil(img: Image.Image) -> Image.Image:
    """Pure-PIL removal of Dalong.net top-right studio corner watermark."""
    im = img.convert("RGB")
    w, h = im.size
    box_h = min(32, h // 10)
    box_w = min(135, w // 3)
    if box_h < 10 or box_w < 40:
        return im
    ref_x0 = max(0, w - box_w - 45)
    ref_x1 = max(ref_x0 + 10, w - box_w - 5)
    ref_crop = im.crop((ref_x0, 2, ref_x1, box_h))
    ref_px = list(ref_crop.getdata())
    if not ref_px:
        return im
    n = len(ref_px)
    means = [sum(p[c] for p in ref_px) / n for c in range(3)]
    var = sum((p[c] - means[c]) ** 2 for p in ref_px for c in range(3)) / (3 * n)
    if math.sqrt(var) < 28.0:
        med = tuple(sorted(p[c] for p in ref_px)[n // 2] for c in range(3))
        corner = im.crop((w - box_w, 0, w, box_h))
        cpx = list(corner.getdata())
        diff_cnt = sum(1 for p in cpx if max(abs(p[0] - med[0]), abs(p[1] - med[1]), abs(p[2] - med[2])) > 28)
        if diff_cnt / max(1, len(cpx)) < 0.35:
            patch = Image.new("RGB", (box_w, box_h), med)
            im.paste(patch, (w - box_w, 0))
    return im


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
            time.sleep(0.8 * (attempt + 1))
    raise last_err


def download_dalong_assets(manifest: dict) -> None:
    jobs = []
    for e in manifest["catalog"]:
        sel = select_photos(e)
        if e["id"] in EVAL_URL_OVERRIDES:
            sel["eval"] = {"url": EVAL_URL_OVERRIDES[e["id"]]}
        for v in ("v1", "v2", "v3"):
            jobs.append((sel[v]["url"], CACHE_DIR / f"catalog_{v}" / f"{e['id']}.jpg"))
        if e["eval_tier"] in ("T1_pose", "T2_closeup"):
            jobs.append((sel["eval"]["url"], CACHE_DIR / "eval_hi" / f"{e['id']}.jpg"))
    for i, e in enumerate(manifest["unknown"]):
        if i < 10:
            sel = select_photos(e)
            jobs.append((sel["eval"]["url"], CACHE_DIR / "unk_hi" / f"{e['id']}.jpg"))

    todo = [j for j in jobs if not j[1].exists()]
    print(f"[Dalong] Total images: {len(jobs)}, downloading {len(todo)}...", flush=True)
    if not todo:
        return

    def dl(job):
        url, dst = job
        dst.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(0.05)
        img = clean_dalong_watermark_pil(download_image(url))
        img.save(dst, format="JPEG", quality=92)

    failed = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(dl, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as exc:
                failed.append((futs[f][0], str(exc)))
            if k % 60 == 0 or k == len(todo):
                print(f"  downloaded {k}/{len(todo)} (failed {len(failed)})", flush=True)
    if failed:
        print(f"[WARN] {len(failed)} downloads failed; falling back to docs/assets for failed ones: {failed[:5]}")


def fit(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.copy()
    im.thumbnail((w, h), Image.LANCZOS)
    return im


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int = 24, fill=(29, 78, 216)):
    font = ImageFont.load_default(size=size)
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 5, bbox[1] - 3, bbox[2] + 5, bbox[3] + 3), fill=fill)
    draw.text((x, y), text, font=font, fill="white")


def build_model_id_suite(bench: dict) -> None:
    """Suite A: 120 blind sheets (100 known + 20 unknown) with 3-view high-res catalog."""
    out_sheets = PUB_DIR / "model_id" / "sheets"
    out_sheets.mkdir(parents=True, exist_ok=True)

    kits = bench["kits"]
    unknowns = bench["unknowns"]
    kit_by_id = {k["id"]: k for k in kits}
    group_of = {k["id"]: k["group"] for k in kits}

    # Known items: exact Step-7 af_top3 U same-MS group (identical to experiments/claude_rerank/)
    items = []
    for k in kits:
        top3_ids = [c["id"] for c in k["af_top3"]]
        cands = list(top3_ids)
        g = group_of[cands[0]]
        if g != "UNIQUE":
            cands += [kid for kid in sorted(group_of) if group_of[kid] == g and kid not in cands]
        margin = round(k["af_top3"][0]["score"] - k["af_top3"][1]["score"], 4)
        q_hi = CACHE_DIR / "eval_hi" / f"{k['id']}.jpg"
        q_path = q_hi if (k["eval_tier"] in ("T1_pose", "T2_closeup") and q_hi.exists()) else (ASSETS / "eval" / f"{k['id']}.jpg")
        items.append({
            "kind": "known",
            "true_id": k["id"],
            "name": k["name"],
            "grade": k["grade"],
            "group": k["group"],
            "is_hard_group": k["is_hard_group"],
            "eval_tier": k["eval_tier"],
            "step7_top1_id": top3_ids[0],
            "step7_top3": top3_ids,
            "step7_margin": margin,
            "candidates_raw": cands,
            "query_path": q_path,
        })

    # Unknown items: exact inference-time rule from closest_cat_id U same-MS group (padded to 4 if needed)
    for idx, u in enumerate(unknowns):
        c0 = u["closest_cat_id"]
        cands = [c0]
        g = group_of[c0]
        if g != "UNIQUE":
            cands += [kid for kid in sorted(group_of) if group_of[kid] == g and kid not in cands]
        # Pad with same-series or same-grade deterministic distractors so unknown sheets have >= 4 candidates
        base_k = kit_by_id[c0]
        for cand_k in kits:
            if len(cands) >= 4:
                break
            if cand_k["id"] not in cands and (cand_k["series"] == base_k["series"] or cand_k["grade"] == base_k["grade"]):
                cands.append(cand_k["id"])
        u_hi = CACHE_DIR / "unk_hi" / f"{u['id']}.jpg"
        q_path = u_hi if (idx < 10 and u_hi.exists()) else (ASSETS / "unknown" / f"{u['id']}.jpg")
        items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "name": u["name"],
            "grade": u["grade"],
            "difficulty": u["difficulty"],
            "closest_cat_id": c0,
            "step7_top1_id": c0,
            "step7_margin": round(float(u["margin"]), 4),
            "candidates_raw": cands,
            "query_path": q_path,
        })

    rng = random.Random(20261206)
    rng.shuffle(items)

    W, H, LEFT_W, PAD = 1456, 780, 520, 10
    keys = {}
    batches = [[] for _ in range(4)]

    for idx, item in enumerate(items):
        qid = f"M{idx + 1:03d}"
        cands = list(item["candidates_raw"])
        rng.shuffle(cands)
        letters = list(string.ascii_uppercase[: len(cands)])
        letter_map = dict(zip(letters, cands))

        # Render 3-view contact sheet
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        q_im = fit(Image.open(item["query_path"]).convert("RGB"), LEFT_W - 2 * PAD, H - 60)
        canvas.paste(q_im, (PAD + (LEFT_W - 2 * PAD - q_im.width) // 2, 50 + (H - 60 - q_im.height) // 2))
        draw_label(draw, (PAD + 6, 10), f"{qid} · QUERY", size=24, fill=(20, 23, 26))
        draw.line((LEFT_W, 0, LEFT_W, H), fill=(180, 180, 180), width=3)

        n = len(cands)
        cols = 1 if n <= 4 else 2
        rows = math.ceil(n / cols)
        cell_w = (W - LEFT_W - PAD) // cols
        cell_h = (H - PAD) // rows
        for j, (letter, kid) in enumerate(zip(letters, cands)):
            r, c = divmod(j, cols)
            x0, y0 = LEFT_W + PAD + c * cell_w, PAD // 2 + r * cell_h
            draw.rectangle((x0, y0, x0 + cell_w - PAD, y0 + cell_h - 4), outline=(200, 200, 200), width=2)
            draw_label(draw, (x0 + 6, y0 + 6), letter, size=26, fill=(29, 78, 216))
            vx0 = x0 + 42
            vw = (cell_w - PAD - 46) // 3
            for k_idx, v in enumerate(("v1", "v2", "v3")):
                vp = CACHE_DIR / f"catalog_{v}" / f"{kid}.jpg"
                if not vp.exists():
                    vp = ASSETS / "catalog" / f"{kid}.jpg"
                im = fit(Image.open(vp).convert("RGB"), vw - 4, cell_h - 12)
                canvas.paste(im, (vx0 + k_idx * vw + (vw - im.width) // 2, y0 + 5 + (cell_h - 10 - im.height) // 2))

        sheet_path = out_sheets / f"{qid}.jpg"
        canvas.save(sheet_path, format="JPEG", quality=88)

        b_idx = idx // 30
        batches[b_idx].append({
            "qid": qid,
            "sheet": str(sheet_path),
            "candidates": {L: f"{kit_by_id[kid]['name']} [{kit_by_id[kid]['grade']}]" for L, kid in letter_map.items()},
        })
        gt_letter = next((L for L, kid in letter_map.items() if kid == item["true_id"]), None)
        keys[qid] = {
            **{k: v for k, v in item.items() if k != "query_path"},
            "letter_map": letter_map,
            "gt_letter": gt_letter,
            "n_candidates": len(cands),
            "batch": b_idx + 1,
        }

    for b_idx, b_items in enumerate(batches, 1):
        (PUB_DIR / "model_id" / f"batch_{b_idx}.json").write_text(
            json.dumps(b_items, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    (KEY_DIR / "model_id_keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=1), encoding="utf-8")

    known_recall = sum(1 for v in keys.values() if v["kind"] == "known" and v["gt_letter"] is not None)
    avg_cands = sum(v["n_candidates"] for v in keys.values()) / len(keys)
    print(f"[Suite A Model-ID] 120 sheets built (4x30), known recall={known_recall}/100, avg_cands={avg_cands:.2f}")


def part_visual_vec(path: Path, rot: int = 0) -> list[float]:
    im = Image.open(path).convert("RGB").rotate(rot).resize((24, 24), Image.BILINEAR)
    px = list(im.getdata())
    v = []
    for r, g, b in px:
        if r > 238 and g > 238 and b > 238:
            v.extend([0.0, 0.0, 0.0])
        else:
            v.extend([r / 255.0 - 0.5, g / 255.0 - 0.5, b / 255.0 - 0.5])
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def build_parts_id_suite(bench: dict) -> None:
    """Suite B: 100 blind sheets (80 known + 20 unknown) with full-res 260x260 runner crops."""
    out_sheets = PUB_DIR / "parts_id" / "sheets"
    out_sheets.mkdir(parents=True, exist_ok=True)

    pb = bench["parts_benchmark"]
    parts = pb["parts"]
    unknowns = pb["unknowns"]
    part_by_id = {p["id"]: p for p in parts}

    cat_vecs = {p["id"]: [part_visual_vec(ASSETS / "parts" / "runner" / f"{p['id']}.jpg", r) for r in (0, 90, 180, 270)] for p in parts}

    def fill_to_5(seed_ids: list[str], q_path: Path) -> list[str]:
        qv = part_visual_vec(q_path, 0)
        cands = list(seed_ids)
        scored = []
        for cp in parts:
            if cp["id"] in cands:
                continue
            s = max(dot(qv, rv) for rv in cat_vecs[cp["id"]])
            scored.append((s, cp["id"]))
        scored.sort(reverse=True)
        for _, cid in scored:
            if len(cands) >= 5:
                break
            cands.append(cid)
        return cands[:5]

    items = []
    for p in parts:
        qp = ASSETS / "parts" / "query" / f"{p['id']}.jpg"
        top3_ids = [c["id"] for c in p["p5_top3"]]
        cands = fill_to_5(top3_ids, qp)
        items.append({
            "kind": "known",
            "true_id": p["id"],
            "kit_code": p["kit_code"],
            "kit_name": p["kit_name"],
            "part_code": p["part_code"],
            "name_jp": p["name_jp"],
            "category": p["category"],
            "color_group": p["color_group"],
            "primary_tier": p["primary_tier"],
            "p5_top1_id": top3_ids[0],
            "p5_margin": round(float(p["p5_margin"]), 4),
            "candidates_raw": cands,
            "query_path": qp,
        })

    for u in unknowns:
        qp = ASSETS / "parts" / "unknown" / f"{u['id']}.jpg"
        c0 = u["closest_part_id"]
        cands = fill_to_5([c0], qp)
        items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "kit_name": u["kit_name"],
            "name_jp": u["name_jp"],
            "difficulty": u["difficulty"],
            "primary_tier": u["primary_tier"],
            "closest_part_id": c0,
            "p5_top1_id": c0,
            "p5_margin": round(float(u["margin"]), 4),
            "candidates_raw": cands,
            "query_path": qp,
        })

    rng = random.Random(20261207)
    rng.shuffle(items)

    # Full-res 260x260 parts layout: 1280x660 (zero downscale of 260x260 runner & query crops)
    W, H, LEFT_W = 1280, 660, 350
    keys = {}
    batches = [[] for _ in range(4)]

    for idx, item in enumerate(items):
        qid = f"P{idx + 1:03d}"
        cands = list(item["candidates_raw"])
        rng.shuffle(cands)
        letters = ["A", "B", "C", "D", "E"]
        letter_map = dict(zip(letters, cands))

        canvas = Image.new("RGB", (W, H), (248, 248, 246))
        draw = ImageDraw.Draw(canvas)
        q_im = fit(Image.open(item["query_path"]).convert("RGB"), 310, 310)
        canvas.paste(q_im, ((LEFT_W - q_im.width) // 2, (H - q_im.height) // 2 + 12))
        draw_label(draw, (14, 14), f"{qid} · QUERY PART", size=22, fill=(20, 23, 26))
        draw.text((14, H - 36), "Note: Query may be rotated 0-360 deg", fill=(90, 95, 105), font=ImageFont.load_default(size=15))
        draw.line((LEFT_W, 0, LEFT_W, H), fill=(185, 185, 185), width=3)

        # 3 on top row (A,B,C), 2 on bottom row (D,E) — each cell 300x315 with 260x260 image
        positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        cell_w, cell_h = 304, 318
        for (r, c), (letter, pid) in zip(positions, letter_map.items()):
            x0 = LEFT_W + 12 + c * cell_w
            y0 = 12 + r * cell_h
            draw.rectangle((x0, y0, x0 + cell_w - 10, y0 + cell_h - 10), fill=(255, 255, 255), outline=(200, 200, 200), width=2)
            draw_label(draw, (x0 + 8, y0 + 8), f"CAND {letter}", size=20, fill=(29, 78, 216))
            rim = fit(Image.open(ASSETS / "parts" / "runner" / f"{pid}.jpg").convert("RGB"), 260, 260)
            canvas.paste(rim, (x0 + (cell_w - 10 - rim.width) // 2, y0 + 42 + (260 - rim.height) // 2))

        sheet_path = out_sheets / f"{qid}.jpg"
        canvas.save(sheet_path, format="JPEG", quality=90)

        b_idx = idx // 25
        batches[b_idx].append({
            "qid": qid,
            "sheet": str(sheet_path),
            "candidates": {
                L: f"{part_by_id[pid]['kit_name']} / {part_by_id[pid]['part_code']} ({part_by_id[pid]['name_jp']})"
                for L, pid in letter_map.items()
            },
        })
        gt_letter = next((L for L, pid in letter_map.items() if pid == item["true_id"]), None)
        keys[qid] = {
            **{k: v for k, v in item.items() if k != "query_path"},
            "letter_map": letter_map,
            "gt_letter": gt_letter,
            "batch": b_idx + 1,
        }

    for b_idx, b_items in enumerate(batches, 1):
        (PUB_DIR / "parts_id" / f"batch_{b_idx}.json").write_text(
            json.dumps(b_items, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    (KEY_DIR / "parts_id_keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=1), encoding="utf-8")

    known_recall = sum(1 for v in keys.values() if v["kind"] == "known" and v["gt_letter"] is not None)
    print(f"[Suite B Parts-ID] 100 sheets built (4x25), known recall={known_recall}/80")


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SCRIPTS / "dataset_manifest_raw.json").read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    download_dalong_assets(manifest)
    build_model_id_suite(bench)
    build_parts_id_suite(bench)


if __name__ == "__main__":
    main()
