#!/usr/bin/env python3
"""Inference-time automatic background removal & tight foreground crop cache (zero leakage, with failsafe)."""
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from rembg import remove, new_session

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"


def letterbox_square(img: Image.Image, fill):
    w, h = img.size
    s = max(w, h)
    canvas = Image.new(img.mode, (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def tight_crop_and_pad(rgba: Image.Image, orig_rgb: Image.Image, pad_bg=(242, 242, 242), margin_ratio=0.06):
    """Tightly crop around foreground alpha mask with failsafe if segmentation under-detects."""
    arr = np.array(rgba.convert("RGBA"))
    alpha = arr[:, :, 3]
    h, w = alpha.shape
    fg_mask = alpha > 55
    fg_ratio = float(fg_mask.mean())

    # Failsafe: if segmentation dropped the subject (<6% coverage), fall back gracefully to original letterbox
    if fg_ratio < 0.06:
        mask = Image.new("L", orig_rgb.size, 255)
        return letterbox_square(orig_rgb, pad_bg), letterbox_square(mask, 0), True

    # Keep alpha crisp on interior (>90 -> 255) to avoid semi-transparent white armor bleed
    alpha_clean = np.where(alpha > 90, 255, np.where(alpha < 35, 0, alpha)).astype(np.uint8)
    arr[:, :, 3] = alpha_clean
    rgba_clean = Image.fromarray(arr, mode="RGBA")

    ys, xs = np.where(alpha_clean > 55)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    mx, my = int(bw * margin_ratio), int(bh * margin_ratio)
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)

    crop_rgba = rgba_clean.crop((x0, y0, x1, y1))
    bg = Image.new("RGBA", crop_rgba.size, (*pad_bg, 255))
    comp_rgb = Image.alpha_composite(bg, crop_rgba).convert("RGB")
    mask_l = crop_rgba.split()[-1]
    return letterbox_square(comp_rgb, pad_bg), letterbox_square(mask_l, 0), False


def fast_studio_mask(img: Image.Image) -> Image.Image | None:
    """Fast corner flood-fill for clean white studio catalog photos (preserves crisp white armor)."""
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape
    # Sample 4 corner patches
    corners = np.concatenate([
        arr[0:10, 0:10].reshape(-1, 3),
        arr[0:10, w-10:w].reshape(-1, 3),
        arr[h-10:h, 0:10].reshape(-1, 3),
        arr[h-10:h, w-10:w].reshape(-1, 3),
    ], axis=0)
    if corners.std() > 22.0 or corners.mean() < 190.0:
        return None  # Not a uniform studio backdrop -> fallback to neural segmenter

    # Flood fill from all 4 corners on Lab image with gentle tolerance
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    tol = (10, 10, 10)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    for sx, sy in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3), (w // 2, 2)]:
        if ff_mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(bgr.copy(), ff_mask, (sx, sy), 255, tol, tol, flags)

    bg = ff_mask[1:-1, 1:-1] > 0
    fg = (~bg).astype(np.uint8) * 255
    # Clean tiny specs via morphological open/close
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg_ratio = float((fg > 128).mean())
    if fg_ratio < 0.08 or fg_ratio > 0.92:
        return None
    rgba = np.dstack([arr, fg])
    return Image.fromarray(rgba, mode="RGBA")


def process_folder(src_dir: Path, dst_dir: Path, session, label: str, allow_fast_studio: bool = False, start: int = 0, end: int | None = None):
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob("*.jpg"))[start:end]
    t0 = time.time()
    done = 0
    fallbacks = 0
    fast_hits = 0
    for f in files:
        out_img = dst_dir / f.name
        out_msk = dst_dir / (f.stem + "_mask.png")
        if out_img.exists() and out_msk.exists():
            done += 1
            continue
        im = Image.open(f).convert("RGB")
        im_small = im.copy()
        im_small.thumbnail((420, 420), Image.LANCZOS)

        rgba = fast_studio_mask(im_small) if allow_fast_studio else None
        if rgba is not None:
            fast_hits += 1
        else:
            rgba = remove(im_small, session=session)

        clean_rgb, clean_mask, fb = tight_crop_and_pad(rgba, im_small)
        if fb:
            fallbacks += 1
        clean_rgb.save(out_img, format="JPEG", quality=92)
        clean_mask.save(out_msk, format="PNG")
        done += 1
        if done % 15 == 0 or done == len(files):
            dt = time.time() - t0
            print(f"[{label}] {done}/{len(files)} ({dt:.1f}s, fast={fast_hits}, failsafe={fallbacks})")


def main():
    import sys
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"Loading isnet-general-use (part={part})...")
    sess_isnet = new_session("isnet-general-use")

    if part in ("all", "eval_a"):
        process_folder(DATA_DIR / "eval_final", DATA_DIR / "nobg_eval", sess_isnet, "eval_a", allow_fast_studio=False, start=0, end=50)
    if part in ("all", "eval_b"):
        process_folder(DATA_DIR / "eval_final", DATA_DIR / "nobg_eval", sess_isnet, "eval_b", allow_fast_studio=False, start=50, end=100)
    if part in ("all", "unknown"):
        process_folder(DATA_DIR / "unknown_final", DATA_DIR / "nobg_unknown", sess_isnet, "unknown", allow_fast_studio=False)
    if part in ("all", "catalog"):
        process_folder(DATA_DIR / "catalog_v1", DATA_DIR / "nobg_v1", sess_isnet, "catalog_v1", allow_fast_studio=True)
        process_folder(DATA_DIR / "catalog_v2", DATA_DIR / "nobg_v2", sess_isnet, "catalog_v2", allow_fast_studio=True)
        process_folder(DATA_DIR / "catalog_v3", DATA_DIR / "nobg_v3", sess_isnet, "catalog_v3", allow_fast_studio=True)

        # Copy 4 visual before/after demo pairs into docs/assets/bg_demo/ for the HTML report
        demo_dir = ROOT / "docs" / "assets" / "bg_demo"
        demo_dir.mkdir(parents=True, exist_ok=True)
        for kid in ["K003", "K009", "K025", "K033"]:
            src_before = DATA_DIR / "eval_final" / f"{kid}.jpg"
            src_after = DATA_DIR / "nobg_eval" / f"{kid}.jpg"
            if src_before.exists() and src_after.exists():
                for tag, src in [("before", src_before), ("after", src_after)]:
                    im = Image.open(src).convert("RGB")
                    im.thumbnail((320, 320), Image.LANCZOS)
                    im.save(demo_dir / f"{kid}_{tag}.jpg", format="JPEG", quality=84)

        # Copy 3-view multiview catalog demo thumbnails for K001, K007, K025
        mv_dir = ROOT / "docs" / "assets" / "multiview_demo"
        mv_dir.mkdir(parents=True, exist_ok=True)
        for kid in ["K001", "K007", "K025"]:
            for v in ["v1", "v2", "v3"]:
                src = DATA_DIR / f"catalog_{v}" / f"{kid}.jpg"
                if src.exists():
                    im = Image.open(src).convert("RGB")
                    im.thumbnail((280, 280), Image.LANCZOS)
                    im.save(mv_dir / f"{kid}_{v}.jpg", format="JPEG", quality=82)

    print(f"Background removal part={part} COMPLETE!")


if __name__ == "__main__":
    main()
