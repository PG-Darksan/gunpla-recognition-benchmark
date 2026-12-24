#!/usr/bin/env python3
"""Phase 1: Build preprocessing, segmentation (rembg), deskew, domain ROI, and silhouette caches
for Smartphone & Display Model-ID (100+100) and Parts-ID (80+80) benchmarks.
"""
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove

UNPACKED_ASSETS = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked/blobs/assets/cd"
)
CACHE_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/preproc"
)

TASKS = [
    ("smartphone", "m_cat"),
    ("smartphone", "m_eval"),
    ("smartphone", "p_cat"),
    ("smartphone", "p_query"),
    ("display", "m_cat"),
    ("display", "m_eval"),
    ("display", "p_cat"),
    ("display", "p_query"),
]


def pad_letterbox_rgb(arr: np.ndarray, pad_val: int = 255, margin_ratio: float = 0.06) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(2, int(round(max(h, w) * margin_ratio)))
    side = max(h, w) + 2 * m
    canvas = np.full((side, side, 3), pad_val, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = arr
    return canvas


def bbox_lum_crop(rgb: np.ndarray) -> np.ndarray:
    """Replicate Gunpla-style white-background luminance BBox crop."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Estimate border brightness
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_bright = float(np.median(border))
    if bg_bright > 215:
        mask = gray < 245
    elif bg_bright < 35:
        mask = gray > 25
    else:
        return rgb
    ys, xs = np.where(mask)
    if len(ys) < 0.03 * gray.size:
        return rgb
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return rgb[y0:y1, x0:x1]


def extract_rembg_mask(rgb: np.ndarray, session) -> np.ndarray:
    """Return soft alpha mask uint8 [H, W] from rembg."""
    pil_in = Image.fromarray(rgb)
    # Upscale tiny images slightly before rembg for cleaner edges
    h, w = rgb.shape[:2]
    scale = 1.0
    if max(h, w) < 320:
        scale = 320.0 / max(h, w)
        pil_in = pil_in.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    rgba = remove(pil_in, session=session)
    alpha = np.array(rgba.split()[-1], dtype=np.uint8)
    if scale != 1.0:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
    return alpha


def keep_main_component(bin_mask: np.ndarray, min_rel_area: float = 0.25) -> np.ndarray:
    """Keep largest connected component (plus major components >= min_rel_area * max_area).
    For toolkit removal (e.g. iFixit screwdrivers beside screen), min_rel_area=0.35 drops small tools.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_labels <= 1:
        return bin_mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = int(np.argmax(areas)) + 1
    max_area = float(areas[max_idx - 1])
    out = np.zeros_like(bin_mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= max_area * min_rel_area:
            out[labels == i] = 255
    return out


def keep_strict_largest_component(bin_mask: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_labels <= 1:
        return bin_mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = int(np.argmax(areas)) + 1
    out = np.zeros_like(bin_mask)
    out[labels == max_idx] = 255
    return out


def composite_on_white(rgb: np.ndarray, alpha: np.ndarray, tight_crop: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    a = alpha.astype(np.float32) / 255.0
    comp = (rgb.astype(np.float32) * a[..., None] + 255.0 * (1.0 - a[..., None])).clip(0, 255).astype(np.uint8)
    bin_m = (alpha >= 80).astype(np.uint8) * 255
    if not tight_crop:
        return comp, bin_m
    ys, xs = np.where(bin_m > 0)
    if len(ys) < 0.02 * bin_m.size:
        return rgb, np.full(rgb.shape[:2], 255, dtype=np.uint8)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return comp[y0:y1, x0:x1], bin_m[y0:y1, x0:x1]


def deskew_by_mask(comp_rgb: np.ndarray, bin_mask: np.ndarray, max_angle: float = 42.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Estimate principal tilt via minAreaRect and deskew within [-max_angle, +max_angle]."""
    pts = cv2.findNonZero(bin_mask)
    if pts is None or len(pts) < 30:
        return comp_rgb, bin_mask, 0.0
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect
    # OpenCV angle in (0, 90]; normalize to smallest rotation to horizontal/vertical
    if angle > 45.0:
        rot = angle - 90.0
    else:
        rot = angle
    # Only deskew meaningful tilts (between 4 deg and max_angle)
    if abs(rot) < 4.0 or abs(rot) > max_angle:
        return comp_rgb, bin_mask, 0.0
    h, w = comp_rgb.shape[:2]
    pad = int(math.ceil(math.hypot(h, w) * 0.35))
    rgb_p = cv2.copyMakeBorder(comp_rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    m_p = cv2.copyMakeBorder(bin_mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ph, pw = rgb_p.shape[:2]
    M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), rot, 1.0)
    rgb_r = cv2.warpAffine(rgb_p, M, (pw, ph), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    m_r = cv2.warpAffine(m_p, M, (pw, ph), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ys, xs = np.where(m_r > 0)
    if len(ys) < 20:
        return comp_rgb, bin_mask, 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return rgb_r[y0:y1, x0:x1], m_r[y0:y1, x0:x1], float(rot)


def make_silhouette_struct(comp_rgb: np.ndarray, bin_mask: np.ndarray) -> np.ndarray:
    """Color- & texture-invariant 3-channel structural representation:
    Ch0: filled silhouette mask (inverted on white)
    Ch1: signed/normalized distance transform inside silhouette (captures thin flex cables vs body!)
    Ch2: external contour + high-threshold structural edges inside mask
    """
    m = pad_letterbox_rgb(cv2.cvtColor(bin_mask, cv2.COLOR_GRAY2RGB), pad_val=0, margin_ratio=0.08)[:, :, 0]
    m_bin = (m > 127).astype(np.uint8)
    # Distance transform captures thickness profile (e.g., thin protruding flex cable vs thick panel)
    dist = cv2.distanceTransform(m_bin, cv2.DIST_L2, 5)
    if dist.max() > 0:
        dist_n = (dist / dist.max() * 255.0).astype(np.uint8)
    else:
        dist_n = np.zeros_like(m)
    # Contour + structural edges
    rgb_pad = pad_letterbox_rgb(comp_rgb, pad_val=255, margin_ratio=0.08)
    gray = cv2.cvtColor(rgb_pad, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 60, 160)
    # Keep mask contour strongly + internal edges moderately
    contours_img = cv2.morphologyEx(m_bin * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_ch = np.maximum(contours_img, (edges * 0.6).astype(np.uint8))

    # Compose visually meaningful RGB for ViT backbones (white background, crisp black outline, shaded thickness)
    vis = np.full((m.shape[0], m.shape[1], 3), 255, dtype=np.uint8)
    # Inside silhouette: soft gray based on distance transform, dark crisp contour
    inside = m_bin > 0
    vis[inside, 0] = (220 - (dist_n[inside].astype(np.float32) * 0.55)).clip(40, 220).astype(np.uint8)
    vis[inside, 1] = (220 - (dist_n[inside].astype(np.float32) * 0.55)).clip(40, 220).astype(np.uint8)
    vis[inside, 2] = (230 - (dist_n[inside].astype(np.float32) * 0.45)).clip(60, 230).astype(np.uint8)
    # Crisp dark edges
    em = edge_ch > 40
    vis[em] = np.minimum(vis[em], (255 - edge_ch[em])[..., None])
    return vis


def make_gray_clahe_edge(comp_rgb: np.ndarray, bin_mask: np.ndarray) -> np.ndarray:
    """Color-invariant grayscale + CLAHE local contrast + contour emphasis (helps cross-color / front-back)."""
    gray = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    eq = clahe.apply(gray)
    # Keep background pure white
    eq[bin_mask == 0] = 255
    edges = cv2.Canny(cv2.GaussianBlur(eq, (3, 3), 0), 50, 140)
    out = np.stack([eq, eq, eq], axis=-1)
    # Darken edges slightly to accentuate holes/bezels/camera rings/connectors
    em = (edges > 0) & (bin_mask > 0)
    out[em] = (out[em].astype(np.float32) * 0.45).astype(np.uint8)
    return out


def make_smartphone_rois(comp_rgb: np.ndarray, bin_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Domain-specific Smartphone ROIs:
    - sp_top: Upper 58% of segmented phone (focuses on camera island & notch/bezel)
    - sp_desat: Center screen-area desaturated / dimmed wallpaper suppression (retains hardware geometry & outer color)
    """
    h, w = comp_rgb.shape[:2]
    top_h = max(16, int(round(h * 0.58)))
    sp_top = comp_rgb[:top_h, :]

    # Suppress vibrant wallpaper colors (high saturation regions inside phone body)
    hsv = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2HSV)
    # Keep structure (V) and contour, suppress high-S colorful wallpaper pixels
    s = hsv[:, :, 1].astype(np.float32)
    hsv_desat = hsv.copy()
    hsv_desat[:, :, 1] = (s * 0.18).astype(np.uint8)
    sp_desat = cv2.cvtColor(hsv_desat, cv2.COLOR_HSV2RGB)
    sp_desat[bin_mask == 0] = 255
    return {"sp_top": sp_top, "sp_desat": sp_desat}


def make_display_rois(comp_rgb: np.ndarray, bin_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Domain-specific Display ROIs:
    - dp_stand: Lower 48% of segmented monitor (stand foot, column, lower chin logo)
    - dp_frame: Mask out uniform dark screen interior (V < 42, away from boundary) to emphasize bezel/stand/back
    """
    h, w = comp_rgb.shape[:2]
    y_start = max(0, int(round(h * 0.50)))
    dp_stand = comp_rgb[y_start:, :]

    # Identify large dark interior screen rectangle (low brightness inside upper 78% of monitor)
    gray = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2GRAY)
    dark = ((gray < 48) & (bin_mask > 0)).astype(np.uint8)
    # Erode to keep only interior screen surface, preserving thin bezels & stand
    k = max(3, int(round(min(h, w) * 0.05)))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dark_inner = cv2.erode(dark, ker, iterations=1)
    # Only mask if dark_inner is substantial (>= 15% of foreground)
    fg_area = max(1, int((bin_mask > 0).sum()))
    dp_frame = comp_rgb.copy()
    if dark_inner.sum() >= 0.15 * fg_area:
        # Neutralize dark screen to light uniform gray so ViT ignores black rectangle bulk
        dp_frame[dark_inner > 0] = (235, 237, 240)
    return {"dp_stand": dp_stand, "dp_frame": dp_frame}


def compute_geom_features(bin_mask: np.ndarray) -> list:
    """Compute rotation/mirror-invariant geometric descriptors of the foreground mask."""
    ys, xs = np.where(bin_mask > 0)
    h, w = bin_mask.shape[:2]
    if len(ys) < 10:
        return [1.0, 0.5, 0.5, 1.0] + [0.0] * 7
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    aspect_norm = min(bw, bh) / max(bw, bh)  # rotation-invariant aspect in (0, 1]
    extent = float(len(ys)) / max(1.0, bw * bh)
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perim = float(cv2.arcLength(cnt, True))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / max(1.0, hull_area)
        circularity = 4.0 * math.pi * area / max(1.0, perim * perim)
        m = cv2.moments(cnt)
        hu = cv2.HuMoments(m).flatten()
        hu_log = [float(-np.sign(v) * np.log10(abs(v) + 1e-12)) if abs(v) > 0 else 0.0 for v in hu]
    else:
        solidity, circularity, hu_log = 0.5, 0.5, [0.0] * 7
    return [aspect_norm, extent, solidity, circularity] + hu_log


def main():
    t0 = time.time()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    print("Loading rembg session (silueta — fast 320px segmentation)...", flush=True)
    session = new_session("silueta")
    print(f"rembg session ready in {time.time() - t0:.1f}s", flush=True)

    meta = {}
    total = 0
    for dom, split in TASKS:
        src_dir = UNPACKED_ASSETS / dom / split
        files = sorted(src_dir.glob("*.jpg"))
        is_parts = split.startswith("p_")
        variants = ["bbox_lum", "rembg_white", "rembg_main", "deskew", "silhouette", "gray_edge"]
        if not is_parts and dom == "smartphone":
            variants += ["sp_top", "sp_desat"]
        elif not is_parts and dom == "display":
            variants += ["dp_stand", "dp_frame"]

        for v in variants:
            (CACHE_ROOT / v / dom / split).mkdir(parents=True, exist_ok=True)
        (CACHE_ROOT / "masks" / dom / split).mkdir(parents=True, exist_ok=True)

        task_meta = {}
        fallback_cnt = 0
        deskew_cnt = 0
        reused_cnt = 0
        ts = time.time()
        for f in files:
            rgb = np.array(Image.open(f).convert("RGB"))
            mask_out_path = CACHE_ROOT / "masks" / dom / split / (f.stem + ".png")
            deskew_out_path = CACHE_ROOT / "deskew" / dom / split / f.name
            all_exist = mask_out_path.exists() and all((CACHE_ROOT / v / dom / split / f.name).exists() for v in variants)
            if all_exist:
                dk_arr = np.array(Image.open(deskew_out_path).convert("RGB"))
                dk_mask = ((dk_arr < 246).any(axis=-1)).astype(np.uint8) * 255
                orig_m = np.array(Image.open(mask_out_path).convert("L"))
                fg_ratio = float((orig_m >= 80).mean())
                task_meta[f.stem] = {
                    "orig_hw": list(rgb.shape[:2]),
                    "fg_ratio": round(fg_ratio, 4),
                    "rembg_fallback": False,
                    "deskew_deg": 0.0,
                    "geom": [round(x, 5) for x in compute_geom_features(dk_mask)],
                }
                reused_cnt += 1
                total += 1
                continue

            # 1. Lum bbox crop
            bl = bbox_lum_crop(rgb)
            Image.fromarray(bl).save(CACHE_ROOT / "bbox_lum" / dom / split / f.name, quality=92)

            # 2. rembg mask
            alpha = extract_rembg_mask(rgb, session)
            fg_ratio = float((alpha >= 80).mean())
            if fg_ratio < 0.04 or fg_ratio > 0.995:
                fallback_cnt += 1
                alpha_use = np.full(rgb.shape[:2], 255, dtype=np.uint8)
            else:
                alpha_use = alpha

            # Clean white composite (all significant components)
            comp_w, bin_w = composite_on_white(rgb, alpha_use, tight_crop=True)
            Image.fromarray(comp_w).save(CACHE_ROOT / "rembg_white" / dom / split / f.name, quality=92)
            Image.fromarray(bin_w).save(mask_out_path)

            # Strict largest component (drops iFixit repair tools / separated boxes)
            bin_full = (alpha_use >= 80).astype(np.uint8) * 255
            bin_main_full = keep_strict_largest_component(bin_full)
            alpha_main = np.where(bin_main_full > 0, alpha_use, 0).astype(np.uint8)
            comp_m, bin_m = composite_on_white(rgb, alpha_main, tight_crop=True)
            Image.fromarray(comp_m).save(CACHE_ROOT / "rembg_main" / dom / split / f.name, quality=92)

            # Deskew
            base_rgb = comp_m if is_parts else comp_w
            base_mask = bin_m if is_parts else bin_w
            dk_rgb, dk_mask, rot_deg = deskew_by_mask(base_rgb, base_mask)
            if abs(rot_deg) > 0:
                deskew_cnt += 1
            Image.fromarray(dk_rgb).save(deskew_out_path, quality=92)

            # Silhouette & Gray-Edge (from deskewed main object)
            sil = make_silhouette_struct(dk_rgb, dk_mask)
            Image.fromarray(sil).save(CACHE_ROOT / "silhouette" / dom / split / f.name, quality=92)
            ge = make_gray_clahe_edge(dk_rgb, dk_mask)
            Image.fromarray(ge).save(CACHE_ROOT / "gray_edge" / dom / split / f.name, quality=92)

            # Domain ROIs
            if not is_parts and dom == "smartphone":
                rois = make_smartphone_rois(dk_rgb, dk_mask)
                for rk, rimg in rois.items():
                    Image.fromarray(rimg).save(CACHE_ROOT / rk / dom / split / f.name, quality=92)
            elif not is_parts and dom == "display":
                rois = make_display_rois(dk_rgb, dk_mask)
                for rk, rimg in rois.items():
                    Image.fromarray(rimg).save(CACHE_ROOT / rk / dom / split / f.name, quality=92)

            task_meta[f.stem] = {
                "orig_hw": list(rgb.shape[:2]),
                "fg_ratio": round(fg_ratio, 4),
                "rembg_fallback": fg_ratio < 0.04 or fg_ratio > 0.995,
                "deskew_deg": round(rot_deg, 2),
                "geom": [round(x, 5) for x in compute_geom_features(dk_mask)],
            }
            total += 1
        meta[f"{dom}/{split}"] = task_meta
        print(
            f"Done {dom}/{split}: {len(files)} imgs in {time.time()-ts:.1f}s "
            f"(reused={reused_cnt}, fallback={fallback_cnt}, deskewed={deskew_cnt})",
            flush=True,
        )

    (CACHE_ROOT / "preproc_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"ALL DONE: {total} images preprocessed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
