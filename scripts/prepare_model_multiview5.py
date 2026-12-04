#!/usr/bin/env python3
"""
Prepare full-resolution 5-view catalog (v1..v5, strictly non-overlapping with eval_url)
and blind foreground masks + BBox crops + upper-body bust crops + red contour overlays
for Model-Number ID advanced optimization experiments.
"""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "scripts" / "dataset_manifest_raw.json"
DOCS_ASSETS = ROOT / "docs" / "assets"
OPT_DIR = ROOT / "data" / "model_opt"

EXCLUDE_CAP_KEYWORDS = [
    "比較", "並べ", "一緒", "タバコ", "サイズ", "手首", "ランナー", "シール",
    "説明書", "パッケージ", "ボックス", "箱", "ベース", "スタンドのみ", "付属品",
    "ポリキャップ", "内部フレーム", "フレームのみ", "コックピット", "パイロット",
    "発光", "LED", "旧版", "HGUCと", "MGと", "RGと", "Ver.1", "Ver.2.0と",
    "前作", "他キット", "グループ", "集合",
]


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
            raw = urllib.request.urlopen(req, timeout=25).read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.width < 100 or img.height < 100:
                raise ValueError(f"Small image: {img.size}")
            return img
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise last_err


def select_5_views(entry: dict) -> list[dict]:
    """Deterministically select v1..v5 strictly before min_eval = start_idx + 6 (zero leakage!)."""
    photos = entry["photos"]
    n = len(photos)
    start_idx = 0
    if n > 6 and ("タバコ" in photos[0].get("caption", "") or "サイズ" in photos[0].get("caption", "") or photos[0]["rel"].endswith("_01.jpg")):
        start_idx = 1

    # v1=front, v2=back, v3=3/4 diagonal, v4=4th turnaround angle, v5=5th turnaround / upper-body shot
    # Strictly indices start_idx .. start_idx + 4 (eval pool is >= start_idx + 6 in build_dataset.py!)
    idxs = [min(start_idx + k, n - 1) for k in range(5)]
    return [photos[i] for i in idxs]


def letterbox_square(img: Image.Image, size: int = 384, bg=(242, 241, 237)) -> Image.Image:
    """Aspect-preserving square letterbox that ALWAYS fills the long side to `size` (matching Tab 1)."""
    im = img.convert("RGB")
    w, h = im.size
    sc = size / max(1, max(w, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (size, size), bg)
    can.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return can


def extract_tab1_mask(img: Image.Image, sess_is, sess_u2) -> np.ndarray:
    """Exact Tab 1 blind foreground mask (IS-Net ∪ u2netp union + morphological cleanup)."""
    w, h = img.size
    small = img.copy()
    small.thumbnail((384, 384), Image.Resampling.LANCZOS)
    a_is = np.array(remove(small, session=sess_is).convert("RGBA"))[:, :, 3]
    a_u2 = np.array(remove(small, session=sess_u2).convert("RGBA"))[:, :, 3]
    fg = ((a_is > 60) | (a_u2 > 95)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(fg)
    if cnts:
        max_area = max(cv2.contourArea(c) for c in cnts)
        for c in cnts:
            if cv2.contourArea(c) >= max_area * 0.12:
                cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
    mask_full = (cv2.resize(clean, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    if (mask_full > 127).mean() < 0.04:
        mask_full[:, :] = 255
    return mask_full


def make_bbox_and_bust_crops(img: Image.Image, mask_u8: np.ndarray):
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    ys, xs = np.where(mask_u8 > 127)
    box_area_ratio = 0.0
    if len(ys) >= 40:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        box_area_ratio = ((x1 - x0) * (y1 - y0)) / max(1.0, float(h * w))

    if len(ys) < 40 or box_area_ratio < 0.10:
        crop = arr
        bust = arr[: max(1, int(h * 0.56)), int(w * 0.08): max(int(w * 0.08) + 1, int(w * 0.92))]
        bg_std = float(np.std(arr))
        contour_img = arr.copy()
    else:
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.10)))
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
        crop = arr[cy0:cy1, cx0:cx1]

        # Upper-body bust crop (top 52% of subject bounding box — head V-fin, chest, shoulders!)
        by1 = min(h, y0 + max(32, int(round((y1 - y0) * 0.52))) + pad // 2)
        bust = arr[cy0:by1, cx0:cx1]

        bg_pixels = arr[mask_u8 <= 64]
        bg_std = float(np.std(bg_pixels)) if len(bg_pixels) > 30 else 0.0

        # Red outer contour overlay on original image (matching Tab 1 adaptive contour!)
        contour_img = arr.copy()
        r_dil = max(2, int(round(max(w, h) * 0.005)))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
        mask_dil = cv2.dilate((mask_u8 > 127).astype(np.uint8) * 255, k_dil, iterations=1)
        cnts, _ = cv2.findContours(mask_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = max(3, int(round(max(h, w) * 0.008)))
        cv2.drawContours(contour_img, cnts, -1, (235, 35, 55), thickness=thick, lineType=cv2.LINE_AA)

    return (
        letterbox_square(Image.fromarray(crop), 384),
        letterbox_square(Image.fromarray(bust), 384),
        Image.fromarray(contour_img),
        round(bg_std, 2),
    )


def main():
    force_preproc = "--force-preproc" in sys.argv
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cats = manifest["catalog"]
    unks = manifest["unknown"]

    for v in range(1, 6):
        (OPT_DIR / f"cat_v{v}").mkdir(parents=True, exist_ok=True)
    for sub in ["cat_v1_mask", "cat_v1_bust", "eval_mask", "eval_crop", "eval_bust", "eval_contour",
                "unk_mask", "unk_crop", "unk_bust", "unk_contour"]:
        (OPT_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1) Download 5 non-overlapping turnaround views for all 100 kits
    jobs = []
    for e in cats:
        views = select_5_views(e)
        for vi, ph in enumerate(views, 1):
            dst = OPT_DIR / f"cat_v{vi}" / f"{e['id']}.jpg"
            if not dst.exists():
                jobs.append((e["id"], vi, ph["url"], dst))

    print(f"Catalog v1..v5 to download: {len(jobs)} / 500")
    if jobs:
        def dl(job):
            kid, vi, url, dst = job
            time.sleep(0.05)
            im = clean_dalong_watermark(download_image(url))
            im.save(dst, "JPEG", quality=92)
            return kid, vi

        failed = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(dl, j): j for j in jobs}
            done = 0
            for fut in as_completed(futs):
                done += 1
                try:
                    fut.result()
                except Exception as exc:
                    j = futs[fut]
                    failed.append((j[0], j[1], j[2], str(exc)))
                if done % 100 == 0 or done == len(jobs):
                    print(f"  Downloaded {done}/{len(jobs)} (failed={len(failed)})")
        if failed:
            print("Fallback for failed views using v1:", failed[:5])
            for kid, vi, _, dst in failed:
                v1_p = OPT_DIR / "cat_v1" / f"{kid}.jpg"
                src_p = v1_p if v1_p.exists() else (DOCS_ASSETS / "catalog" / f"{kid}.jpg")
                Image.open(src_p).convert("RGB").save(dst, "JPEG", quality=92)

    # 2) Blind preprocessing on eval (100), unknown (20), and cat_v1 (100) using exact Tab 1 IS-Net ∪ u2netp union
    stats_path = OPT_DIR / "blind_stats.json"
    if stats_path.exists() and not force_preproc:
        print("Loaded cached Model-ID blind preprocessing.")
        return

    print("Running blind IS-Net + u2netp subject segmentation for Model-ID (220 imgs)...")
    sess_is = new_session("isnet-general-use")
    sess_u2 = new_session("u2netp")
    stats = {"eval_bg_std": {}, "unk_bg_std": {}}

    t0 = time.time()
    for e in cats:
        kid = e["id"]
        # Cat v1 mask & bust crop
        c_im = Image.open(OPT_DIR / "cat_v1" / f"{kid}.jpg").convert("RGB")
        c_msk = extract_tab1_mask(c_im, sess_is, sess_u2)
        Image.fromarray(c_msk).save(OPT_DIR / "cat_v1_mask" / f"{kid}.png")
        _, c_bust, _, _ = make_bbox_and_bust_crops(c_im, c_msk)
        c_bust.save(OPT_DIR / "cat_v1_bust" / f"{kid}.jpg", "JPEG", quality=90)

        # Eval mask, BBox crop, bust crop, red contour (strictly from exact Tab 1 docs/assets/eval!)
        q_im = Image.open(DOCS_ASSETS / "eval" / f"{kid}.jpg").convert("RGB")
        q_msk = extract_tab1_mask(q_im, sess_is, sess_u2)
        Image.fromarray(q_msk).save(OPT_DIR / "eval_mask" / f"{kid}.png")
        q_crop, q_bust, q_cnt, bg_std = make_bbox_and_bust_crops(q_im, q_msk)
        q_crop.save(OPT_DIR / "eval_crop" / f"{kid}.jpg", "JPEG", quality=90)
        q_bust.save(OPT_DIR / "eval_bust" / f"{kid}.jpg", "JPEG", quality=90)
        q_cnt.save(OPT_DIR / "eval_contour" / f"{kid}.jpg", "JPEG", quality=90)
        stats["eval_bg_std"][kid] = bg_std

    for u in unks:
        uid = u["id"]
        u_im = Image.open(DOCS_ASSETS / "unknown" / f"{uid}.jpg").convert("RGB")
        u_msk = extract_tab1_mask(u_im, sess_is, sess_u2)
        Image.fromarray(u_msk).save(OPT_DIR / "unk_mask" / f"{uid}.png")
        u_crop, u_bust, u_cnt, bg_std = make_bbox_and_bust_crops(u_im, u_msk)
        u_crop.save(OPT_DIR / "unk_crop" / f"{uid}.jpg", "JPEG", quality=90)
        u_bust.save(OPT_DIR / "unk_bust" / f"{uid}.jpg", "JPEG", quality=90)
        u_cnt.save(OPT_DIR / "unk_contour" / f"{uid}.jpg", "JPEG", quality=90)
        stats["unk_bg_std"][uid] = bg_std

    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"Model-ID 5-view + blind preprocessing complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
