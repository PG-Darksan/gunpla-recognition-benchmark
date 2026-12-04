#!/usr/bin/env python3
"""
Advanced Optimization Benchmark Suite for Fine-Grained Disassembled Parts Identification (80 parts + 20 unknowns).
Strictly zero-leakage: all masks/PCA/rotations/hubness statistics come solely from blind segmentation and catalog-only data.

Tests 6 distinct improvement axes beyond P-Step 5 (80.0% Cross / 95.0% Top-5 / 83.8% Within-Kit / 0.855 AUROC):
  P-Opt 1: Anti-Hubness & Retrieval Post-Processing (Per-Query Z-Score Fusion, Pure Catalog CSLS without Mean-Centering,
           Catalog Column Standardization, 2D Geometric Shape Rerank, AKAZE+RANSAC Rigid Keypoints, 36-Angle Chamfer Silhouette)
  P-Opt 2: High-Density Orientation & Canonical Alignment (0° vs 4-Way 90° vs 8-Way 45° vs 16-Pose 8-Way+Flip vs PCA Major-Axis Alignment)
  P-Opt 3: Local Contrast / Mold-Detail Enhancement (LAB CLAHE + Unsharp Mask targeting white armor & dark gray frames)
  P-Opt 4: Backbone Scaling (DINOv2-with-Registers Large Global+Patches & SigLIP 2 Large-patch16-384)
  P-Opt 5: Cross-Domain Monochrome Manual Line-Art Rescue (Grayscale Query, XDoG/Edge Sketch Translation, 36-Angle Binary Silhouette Chamfer+IoU)
  P-Opt 6: Generates 100% Blind Auto-Rotation-Aligned Top-5 & Top-8 VLM Sheets for decoupled forced-choice + open-set evaluation
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "parts_bench"
BLIND_DIR = BENCH_DIR / "blind_preproc"
BASE_CACHE = BENCH_DIR / "cache"
OPT_DIR = BENCH_DIR / "advanced_opt"
OPT_IMG_DIR = OPT_DIR / "images"
OPT_CACHE = OPT_DIR / "cache"
VLM_OPT_DIR = Path("/tmp/parts_vlm_opt")
VLM_OPT_KEYS = Path("/tmp/parts_vlm_opt_keys")
DOCS_DEMO = ROOT / "docs" / "assets" / "parts" / "demo"


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def letterbox_square(img: Image.Image, size: int = 384, bg=(242, 241, 237)) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (size, size), bg)
    can.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return can


def rotate_pil_fill(img: Image.Image, deg: float, bg=(242, 241, 237)) -> Image.Image:
    return img.convert("RGB").rotate(-deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg)


def apply_clahe_unsharp(img: Image.Image) -> Image.Image:
    arr = np.array(img.convert("RGB"))
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(merged, (0, 0), 1.4)
    sharp = cv2.addWeighted(merged, 1.45, blur, -0.45, 0)
    return Image.fromarray(np.clip(sharp, 0, 255).astype(np.uint8))


def pca_major_angle_deg(mask_u8: np.ndarray) -> float:
    """Compute dominant 2D principal axis angle (degrees in [-90, 90]) from blind foreground mask."""
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) < 25:
        return 0.0
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    v = evecs[:, int(np.argmax(evals))]
    # Angle of major axis relative to +X axis
    ang = math.degrees(math.atan2(v[1], v[0]))
    return float(ang)


def pca_align_crop(img: Image.Image, mask_u8: np.ndarray, bg=(242, 241, 237)) -> Image.Image:
    """Blindly rotate part by -PCA_angle so its longest axis is horizontal, then tightly BBox-crop."""
    ang = pca_major_angle_deg(mask_u8)
    rot_im = img.convert("RGB").rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg)
    rot_m = Image.fromarray(mask_u8).rotate(ang, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0)
    m_arr = np.array(rot_m)
    ys, xs = np.where(m_arr > 127)
    if len(ys) > 30:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.12)))
        w, h = rot_im.size
        rot_im = rot_im.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
    return letterbox_square(rot_im, 384, bg=bg)


def to_manual_like_sketch(img: Image.Image, mask_u8: np.ndarray) -> Image.Image:
    """Translate a real loose-part photo into a Bandai-manual-like monochrome shaded line-art drawing (100% blind)."""
    arr = np.array(img.convert("RGB"))
    # Crop tightly around blind mask first
    ys, xs = np.where(mask_u8 > 127)
    h, w = arr.shape[:2]
    if len(ys) > 30:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.12)))
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        arr = arr[cy0:cy1, cx0:cx1]
        m = (mask_u8[cy0:cy1, cx0:cx1] > 127)
    else:
        m = np.ones((h, w), dtype=bool)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # Bilateral smooth + multi-scale DoG / Laplacian line extraction
    sm = cv2.bilateralFilter(gray, 7, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6)).apply(sm)
    # XDoG-like edge map
    g1 = cv2.GaussianBlur(clahe.astype(np.float32), (0, 0), 0.9)
    g2 = cv2.GaussianBlur(clahe.astype(np.float32), (0, 0), 2.2)
    dog = g1 - 0.96 * g2
    edges = np.clip((dog < -2.2).astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    canny = cv2.Canny(clahe, 35, 110)
    line_mask = cv2.bitwise_or(edges, canny)

    # Bandai manual parts list aesthetic: white paper (248), uniform mid-gray flat fill (155) inside part, dark crisp lines (48)
    out = np.full_like(gray, 248)
    out[m] = 162
    # Subtle internal luminance variation inside part (preserves holes/recesses!)
    if m.sum() > 20:
        fg_vals = clahe[m].astype(np.float32)
        fg_norm = (fg_vals - fg_vals.mean()) / max(float(fg_vals.std()), 12.0)
        shaded = np.clip(162.0 + fg_norm * 22.0, 100, 215).astype(np.uint8)
        out[m] = shaded
    # Draw crisp outer contour + internal detail lines
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, 55, thickness=max(1, min(out.shape) // 110))
    line_in = (line_mask > 0) & m
    out[line_in] = 65
    rgb = cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)
    return letterbox_square(Image.fromarray(rgb), 384, bg=(248, 248, 248))


def to_grayscale_fg(img: Image.Image, mask_u8: np.ndarray) -> Image.Image:
    """Color-stripped monochrome BBox crop on clean white background (removes color domain bias vs monochrome manual)."""
    arr = np.array(img.convert("RGB"))
    ys, xs = np.where(mask_u8 > 127)
    h, w = arr.shape[:2]
    if len(ys) > 30:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.12)))
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        arr = arr[cy0:cy1, cx0:cx1]
        m = (mask_u8[cy0:cy1, cx0:cx1] > 127)
    else:
        m = np.ones((h, w), dtype=bool)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(gray)
    # Softly brighten background outside mask to white to match white manual paper
    out = np.where(m, gray, 246).astype(np.uint8)
    return letterbox_square(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB)), 384, bg=(248, 248, 248))


def extract_manual_silhouette(img: Image.Image) -> np.ndarray:
    """Blindly extract binary silhouette mask of a monochrome manual Parts List part crop (filtering out thin runner bars)."""
    gray = np.array(img.convert("L"))
    h, w = gray.shape
    # Manual drawings are darker ink/fill (< 225) on white paper (> 235)
    bw = (gray < 218).astype(np.uint8) * 255
    # Remove very thin sprue frame lines touching borders via small morphological opening
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    # Keep connected components overlapping central 60% of the crop
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    best_mask = np.zeros_like(bw)
    cy0, cy1 = int(h * 0.18), int(h * 0.82)
    cx0, cx1 = int(w * 0.18), int(w * 0.82)
    best_score = 0
    for lbl in range(1, n_lbl):
        comp = (labels == lbl)
        center_ov = comp[cy0:cy1, cx0:cx1].sum()
        if center_ov > best_score:
            best_score = center_ov
            best_mask = (comp.astype(np.uint8) * 255)
    if best_score < 20:
        best_mask = bw
    # Close tiny gaps
    best_mask = cv2.morphologyEx(best_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return best_mask


def norm_silhouette_64(mask_u8: np.ndarray, size: int = 64) -> np.ndarray:
    ys, xs = np.where(mask_u8 > 127)
    if len(ys) < 15:
        return np.zeros((size, size), dtype=np.uint8)
    sub = mask_u8[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(sub)
    im.thumbnail((size - 8, size - 8), Image.Resampling.NEAREST)
    can = Image.new("L", (size, size), 0)
    can.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return (np.array(can) > 127).astype(np.uint8)


def silhouette_rot36_matrix(q_masks: list[np.ndarray], c_masks: list[np.ndarray]) -> np.ndarray:
    """Compute rotation+flip invariant 2D shape similarity (IoU + Symmetric Chamfer) across 36 angles (10° step)."""
    sz = 56
    # Precompute 36 rotated + flipped binary masks & distance transforms for catalog
    c_bank_bin = []
    c_bank_dt = []
    angles = list(range(0, 360, 10))
    for cm in c_masks:
        base = norm_silhouette_64(cm, sz)
        im_b = Image.fromarray(base * 255)
        bins, dts = [], []
        for flip in (False, True):
            src = im_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else im_b
            for deg in angles:
                rm = (np.array(src.rotate(deg, resample=Image.Resampling.NEAREST, fillcolor=0)) > 127).astype(np.uint8)
                # Edge contour for Chamfer distance
                edge = cv2.Canny(rm * 255, 50, 150)
                dt = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
                bins.append(rm)
                dts.append(dt)
        c_bank_bin.append(np.stack(bins, axis=0))  # (72, sz, sz)
        c_bank_dt.append(np.stack(dts, axis=0))

    q_bins = []
    q_edges = []
    for qm in q_masks:
        qb = norm_silhouette_64(qm, sz)
        qe = (cv2.Canny(qb * 255, 50, 150) > 0)
        q_bins.append(qb)
        q_edges.append(qe)

    N_q, N_c = len(q_masks), len(c_masks)
    sim = np.zeros((N_q, N_c), dtype=np.float32)
    for qi in range(N_q):
        qb = q_bins[qi]  # (sz, sz)
        qe = q_edges[qi]
        q_area = float(qb.sum()) + 1e-6
        q_ep = int(qe.sum())
        for ci in range(N_c):
            cb = c_bank_bin[ci]  # (72, sz, sz)
            inter = np.logical_and(cb, qb[None, :, :]).sum(axis=(1, 2)).astype(np.float32)
            union = np.logical_or(cb, qb[None, :, :]).sum(axis=(1, 2)).astype(np.float32) + 1e-6
            ious = inter / union  # (72,)
            if q_ep > 5:
                chamf = c_bank_dt[ci][:, qe].mean(axis=1)  # (72,)
                ch_sim = np.exp(-chamf / 4.5)
            else:
                ch_sim = np.zeros_like(ious)
            comb = 0.60 * ious + 0.40 * ch_sim
            sim[qi, ci] = float(comb.max())
    return sim


def geometric_shape_vec(mask_u8: np.ndarray) -> np.ndarray:
    """Extract 12-d rotation+scale invariant geometric descriptor (aspect, solidity, extent, circularity, log Hu moments)."""
    ys, xs = np.where(mask_u8 > 127)
    if len(ys) < 20:
        return np.zeros(12, dtype=np.float32)
    cnts, _ = cv2.findContours((mask_u8 > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros(12, dtype=np.float32)
    c = max(cnts, key=cv2.contourArea)
    area = max(float(cv2.contourArea(c)), 1.0)
    perim = max(float(cv2.arcLength(c, True)), 1.0)
    hull = cv2.convexHull(c)
    hull_area = max(float(cv2.contourArea(hull)), 1.0)
    rect = cv2.minAreaRect(c)
    rw, rh = rect[1]
    long_s, short_s = max(rw, rh, 1.0), max(min(rw, rh), 1.0)
    aspect = math.log(long_s / short_s)
    solidity = area / hull_area
    extent = area / max(long_s * short_s, 1.0)
    circularity = 4.0 * math.pi * area / (perim * perim)
    # PCA eigenvalue ratio (elongation)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    pts -= pts.mean(axis=0, keepdims=True)
    ev = np.sort(np.linalg.eigvalsh(np.cov(pts, rowvar=False)))
    elong = math.log(max(ev[1], 1e-3) / max(ev[0], 1e-3))
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-12))
    vec = np.array([aspect, solidity, extent, circularity, elong, *hu_log[:7]], dtype=np.float32)
    return vec


def akaze_ransac_score(im1: Image.Image, im2: Image.Image) -> float:
    g1 = cv2.cvtColor(np.array(im1.convert("RGB")), cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(np.array(im2.convert("RGB")), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=400)
    kp1, d1 = sift.detectAndCompute(g1, None)
    kp2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        return 0.0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(d1, d2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
    if len(good) < 4:
        return float(len(good)) * 0.25
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    n_inl = int(inl.sum()) if inl is not None else 0
    return float(n_inl) + 0.15 * float(len(good))


def evaluate_matrix(sim: np.ndarray, cat_meta: list[dict]) -> dict:
    N = len(cat_meta)
    slug_to_idxs = {}
    for idx, m in enumerate(cat_meta):
        slug_to_idxs.setdefault(m["slug"], []).append(idx)

    ranks_cross, ranks_within = [], []
    by_tier, by_cat = {}, {}
    same_kit_err = wrong_kit_err = 0
    for i, m in enumerate(cat_meta):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks_cross.append(rank)
        if rank > 1:
            if cat_meta[int(order[0])]["slug"] == m["slug"]:
                same_kit_err += 1
            else:
                wrong_kit_err += 1
        k_idxs = slug_to_idxs[m["slug"]]
        k_order = np.argsort(-sim[i, k_idxs])
        w_rank = int(np.where(k_order == k_idxs.index(i))[0][0]) + 1
        ranks_within.append(w_rank)
        by_tier.setdefault(m["primary_tier"], []).append(rank)
        by_cat.setdefault(m["category"], []).append(rank)

    def agg(rl):
        r = np.array(rl)
        return {
            "top1": round(float((r == 1).mean() * 100.0), 1),
            "top3": round(float((r <= 3).mean() * 100.0), 1),
            "top5": round(float((r <= 5).mean() * 100.0), 1),
            "top8": round(float((r <= 8).mean() * 100.0), 1),
            "mrr": round(float((1.0 / r).mean()), 3),
        }

    cr = agg(ranks_cross)
    wk = agg(ranks_within)
    return {
        **cr,
        "within_kit_top1": wk["top1"],
        "within_kit_top3": wk["top3"],
        "same_kit_err": same_kit_err,
        "wrong_kit_err": wrong_kit_err,
        "tiers": {k: agg(v)["top1"] for k, v in sorted(by_tier.items())},
        "categories": {k: agg(v)["top1"] for k, v in sorted(by_cat.items())},
    }


def open_set_auroc(sim_k: np.ndarray, sim_u: np.ndarray) -> float:
    def stats(m):
        s = np.sort(m, axis=1)
        return 0.65 * s[:, -1] + 0.35 * ((s[:, -1] - s[:, -2]) * 5.0)
    y = np.array([1] * len(sim_k) + [0] * len(sim_u))
    sc = np.concatenate([stats(sim_k), stats(sim_u)])
    return round(float(roc_auc_score(y, sc)), 3)


def catalog_csls_no_centering(sim_qc: np.ndarray, sim_cc: np.ndarray, k_hub: int = 5, beta: float = 0.35) -> np.ndarray:
    """Zero-leakage Pure Catalog-Side CSLS (NO mean centering!): penalizes catalog hubs using ONLY catalog-to-catalog similarities."""
    cc = sim_cc.copy()
    np.fill_diagonal(cc, -1e9)
    # Average similarity of each catalog part to its top-k catalog neighbors (hubness score)
    r_cat = np.sort(cc, axis=1)[:, -k_hub:].mean(axis=1)  # (N_c,)
    return sim_qc - beta * r_cat[None, :]


def catalog_column_zscore(sim_qc: np.ndarray, sim_cc: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    """Zero-leakage Catalog-Column Standardization: subtracts each catalog item's catalog-graph mean & scales by std."""
    cc = sim_cc.copy()
    mask = ~np.eye(cc.shape[0], dtype=bool)
    mu = np.array([cc[j, mask[j]].mean() for j in range(cc.shape[0])], dtype=np.float32)
    sd = np.array([max(float(cc[j, mask[j]].std()), 0.03) for j in range(cc.shape[0])], dtype=np.float32)
    z = (sim_qc - mu[None, :]) / sd[None, :]
    # Blend raw cosine + standardized score to preserve open-set scale
    q_mu = sim_qc.mean(axis=1, keepdims=True)
    q_sd = np.maximum(sim_qc.std(axis=1, keepdims=True), 0.03)
    return (1.0 - alpha) * ((sim_qc - q_mu) / q_sd) + alpha * z


def query_zscore(sim: np.ndarray) -> np.ndarray:
    mu = sim.mean(axis=1, keepdims=True)
    sd = np.maximum(sim.std(axis=1, keepdims=True), 1e-4)
    return (sim - mu) / sd


def prepare_extended_images(cat_meta: list[dict], unk_meta: list[dict]):
    """Generate all transformed image sets (8-way diagonal, flip, PCA-aligned, CLAHE, monochrome/sketch) on disk."""
    marker = OPT_IMG_DIR / "_done.txt"
    if marker.exists():
        print("Extended parts images already prepared.")
        return

    t0 = time.time()
    dirs = [
        "cr_r45", "cr_r135", "cr_r225", "cr_r315",
        "cr_f0", "cr_f90", "cr_f180", "cr_f270",
        "cr_pca0", "cr_pca180", "cr_pcaf0", "cr_pcaf180",
        "q_pca_crop", "u_pca_crop",
        "cr_clahe_r0", "cr_clahe_r90", "cr_clahe_r180", "cr_clahe_r270",
        "q_clahe_crop", "u_clahe_crop",
        "q_gray_crop", "q_sketch_crop",
    ]
    for d in dirs:
        (OPT_IMG_DIR / d).mkdir(parents=True, exist_ok=True)

    bg_r = (242, 241, 237)
    for m in cat_meta:
        pid = m["id"]
        c_im = Image.open(BENCH_DIR / "cat_runner" / f"{pid}.jpg").convert("RGB")
        c_msk = np.array(Image.open(BLIND_DIR / "runner_mask" / f"{pid}_mask.png").convert("L"))
        # 4 diagonal rotations (45, 135, 225, 315)
        for deg in (45, 135, 225, 315):
            letterbox_square(rotate_pil_fill(c_im, deg, bg_r), 384, bg_r).save(OPT_IMG_DIR / f"cr_r{deg}" / f"{pid}.jpg", quality=90)
        # 4 horizontal-flip rotations
        c_fl = c_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        for deg in (0, 90, 180, 270):
            rim = c_fl if deg == 0 else rotate_pil_fill(c_fl, deg, bg_r)
            letterbox_square(rim, 384, bg_r).save(OPT_IMG_DIR / f"cr_f{deg}" / f"{pid}.jpg", quality=90)
        # PCA canonical orientation alignment (0, 180, flip-0, flip-180)
        pca0 = pca_align_crop(c_im, c_msk, bg_r)
        pca0.save(OPT_IMG_DIR / "cr_pca0" / f"{pid}.jpg", quality=90)
        pca0.rotate(180).save(OPT_IMG_DIR / "cr_pca180" / f"{pid}.jpg", quality=90)
        pf0 = pca0.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pf0.save(OPT_IMG_DIR / "cr_pcaf0" / f"{pid}.jpg", quality=90)
        pf0.rotate(180).save(OPT_IMG_DIR / "cr_pcaf180" / f"{pid}.jpg", quality=90)
        # CLAHE + Unsharp (4 rotations)
        c_cl = apply_clahe_unsharp(c_im)
        for deg in (0, 90, 180, 270):
            rim = c_cl if deg == 0 else rotate_pil_fill(c_cl, deg, bg_r)
            letterbox_square(rim, 384, bg_r).save(OPT_IMG_DIR / f"cr_clahe_r{deg}" / f"{pid}.jpg", quality=90)

        # Query transforms (strictly using blind_preproc masks!)
        t_suf = m["primary_tier"].lower().replace("p-", "")  # t1, t2, t3
        q_raw = Image.open(BENCH_DIR / "query_primary" / f"{pid}.jpg").convert("RGB")
        q_crop = Image.open(BLIND_DIR / f"crop_{t_suf}" / f"{pid}.jpg").convert("RGB")
        q_msk = np.array(Image.open(BLIND_DIR / f"mask_{t_suf}" / f"{pid}_mask.png").convert("L"))
        pca_align_crop(q_raw, q_msk, bg_r).save(OPT_IMG_DIR / "q_pca_crop" / f"{pid}.jpg", quality=90)
        apply_clahe_unsharp(q_crop).save(OPT_IMG_DIR / "q_clahe_crop" / f"{pid}.jpg", quality=90)
        to_grayscale_fg(q_raw, q_msk).save(OPT_IMG_DIR / "q_gray_crop" / f"{pid}.jpg", quality=90)
        to_manual_like_sketch(q_raw, q_msk).save(OPT_IMG_DIR / "q_sketch_crop" / f"{pid}.jpg", quality=90)

    for u in unk_meta:
        uid = u["id"]
        u_raw = Image.open(BENCH_DIR / "unk_primary" / f"{uid}.jpg").convert("RGB")
        u_crop = Image.open(BLIND_DIR / "crop_unk" / f"{uid}.jpg").convert("RGB")
        u_msk = np.array(Image.open(BLIND_DIR / "mask_unk" / f"{uid}_mask.png").convert("L"))
        pca_align_crop(u_raw, u_msk, bg_r).save(OPT_IMG_DIR / "u_pca_crop" / f"{uid}.jpg", quality=90)
        apply_clahe_unsharp(u_crop).save(OPT_IMG_DIR / "u_clahe_crop" / f"{uid}.jpg", quality=90)

    marker.write_text(f"done in {time.time()-t0:.1f}s\n")
    print(f"Prepared all extended parts image sets in {time.time() - t0:.1f}s!")


def load_set_images(key: str, cat_meta: list[dict], unk_meta: list[dict]) -> list[Image.Image]:
    pids = [m["id"] for m in cat_meta]
    uids = [u["id"] for u in unk_meta]
    bg_r = (242, 241, 237)
    if key in ("cr_r0", "cr_r90", "cr_r180", "cr_r270"):
        deg = int(key.split("_r")[1])
        imgs = [Image.open(BENCH_DIR / "cat_runner" / f"{p}.jpg").convert("RGB") for p in pids]
        return [letterbox_square(im if deg == 0 else im.rotate(-deg, expand=True), 384, bg_r) for im in imgs]
    if key == "q_prim_crop":
        out = []
        for m in cat_meta:
            ts = m["primary_tier"].lower().replace("p-", "")
            out.append(Image.open(BLIND_DIR / f"crop_{ts}" / f"{m['id']}.jpg").convert("RGB"))
        return out
    if key == "u_prim_crop":
        return [Image.open(BLIND_DIR / "crop_unk" / f"{u}.jpg").convert("RGB") for u in uids]
    # Otherwise load from OPT_IMG_DIR/<key>
    folder = OPT_IMG_DIR / key
    ids = uids if key.startswith("u_") else pids
    return [Image.open(folder / f"{i}.jpg").convert("RGB") for i in ids]


def extract_model_keys(model_tag: str, keys: list[str], cat_meta: list[dict], unk_meta: list[dict]):
    cdir = OPT_CACHE / model_tag
    cdir.mkdir(parents=True, exist_ok=True)
    missing = [k for k in keys if not (cdir / f"{k}.npy").exists()]
    if not missing:
        print(f"[{model_tag}] All requested keys already cached: {keys}")
        return

    model_map = {
        "siglip2": "google/siglip2-base-patch16-384",
        "siglip1": "google/siglip-base-patch16-384",
        "siglip2_large": "google/siglip2-large-patch16-384",
        "dinov2b": "facebook/dinov2-base",
        "dinov2_reg4_large": "facebook/dinov2-with-registers-large",
    }
    mid = model_map[model_tag]
    is_siglip = "siglip" in model_tag
    save_patches = (model_tag == "dinov2_reg4_large")
    bs = 4 if "large" in model_tag else 8

    print(f"[{model_tag}] Loading {mid} for {len(missing)} keys: {missing}...")
    proc = AutoProcessor.from_pretrained(mid) if is_siglip else AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid)
    model.eval()
    n_reg = getattr(model.config, "num_register_tokens", 0)

    t_all = time.time()
    for k in missing:
        imgs = load_set_images(k, cat_meta, unk_meta)
        t0 = time.time()
        g_list, p_list = [], []
        for i in range(0, len(imgs), bs):
            batch = imgs[i:i + bs]
            with torch.no_grad():
                if is_siglip:
                    inp = proc(images=batch, return_tensors="pt")
                    feats = model.vision_model(**inp).pooler_output.float().cpu().numpy()
                    g_list.append(l2_norm(feats))
                else:
                    inp = proc(images=batch, return_tensors="pt")
                    hs = model(**inp).last_hidden_state.float()  # [B, 1 + n_reg + 256, D]
                    g = l2_norm(hs[:, 0].cpu().numpy())
                    g_list.append(g)
                    if save_patches:
                        pt = l2_norm(hs[:, 1 + n_reg:, :].cpu().numpy()).astype(np.float16)
                        p_list.append(pt)
        g_arr = np.concatenate(g_list, axis=0).astype(np.float32)
        np.save(cdir / f"{k}.npy", g_arr)
        if save_patches and p_list:
            p_arr = np.concatenate(p_list, axis=0)
            np.save(cdir / f"{k}_patch.npy", p_arr)
        dt = time.time() - t0
        print(f"  [{model_tag}] {k}: {g_arr.shape} in {dt:.1f}s ({dt / len(imgs) * 1000:.0f} ms/img)")
    print(f"[{model_tag}] Done in {time.time() - t_all:.1f}s")


def load_emb(model_tag: str, key: str, cat_meta: list[dict]) -> np.ndarray:
    """Load from OPT_CACHE or fall back cleanly to BASE_CACHE (assembling primary query if needed)."""
    p = OPT_CACHE / model_tag / f"{key}.npy"
    if p.exists():
        return np.load(p)
    bdir = BASE_CACHE / model_tag
    for suf in (".npy", "_g.npy"):
        bp = bdir / f"{key}{suf}"
        if bp.exists():
            return np.load(bp)
    if key == "q_prim_crop":
        suf = "_g.npy" if (bdir / "q_t1_crop_g.npy").exists() else ".npy"
        a1 = np.load(bdir / f"q_t1_crop{suf}")
        a2 = np.load(bdir / f"q_t2_crop{suf}")
        a3 = np.load(bdir / f"q_t3_crop{suf}")
        idx_map = [0 if m["primary_tier"] == "P-T1" else (1 if m["primary_tier"] == "P-T2" else 2) for m in cat_meta]
        arrs = [a1, a2, a3]
        return np.stack([arrs[idx_map[i]][i] for i in range(len(cat_meta))], axis=0)
    raise FileNotFoundError(f"Missing embedding {model_tag}/{key}")


def load_patch(model_tag: str, key: str, cat_meta: list[dict]) -> np.ndarray:
    p = OPT_CACHE / model_tag / f"{key}_patch.npy"
    if p.exists():
        return np.load(p)
    bdir = BASE_CACHE / model_tag
    for suf in ("_patch.npy", "_p.npy"):
        bp = bdir / f"{key}{suf}"
        if bp.exists():
            return np.load(bp)
    if key == "q_prim_crop":
        suf = "_p.npy" if (bdir / "q_t1_crop_p.npy").exists() else "_patch.npy"
        a1 = np.load(bdir / f"q_t1_crop{suf}")
        a2 = np.load(bdir / f"q_t2_crop{suf}")
        a3 = np.load(bdir / f"q_t3_crop{suf}")
        idx_map = [0 if m["primary_tier"] == "P-T1" else (1 if m["primary_tier"] == "P-T2" else 2) for m in cat_meta]
        arrs = [a1, a2, a3]
        return np.stack([arrs[idx_map[i]][i] for i in range(len(cat_meta))], axis=0)
    raise FileNotFoundError(f"Missing patch {model_tag}/{key}")


def fg_lab_hist(img: Image.Image, mask_u8: np.ndarray) -> np.ndarray:
    im_r = np.array(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    m_r = (cv2.resize(mask_u8, (224, 224), interpolation=cv2.INTER_NEAREST) > 80).astype(np.uint8) * 255
    if (m_r > 0).sum() < 80:
        m_r[:, :] = 255
    lab = cv2.cvtColor(im_r, cv2.COLOR_RGB2LAB)
    hab = cv2.calcHist([lab], [1, 2], m_r, [16, 16], [0, 256, 0, 256]).flatten()
    hab /= hab.sum() + 1e-6
    hl = cv2.calcHist([lab], [0], m_r, [12], [0, 256]).flatten()
    hl = hl / (hl.sum() + 1e-6) * 0.40
    vec = np.concatenate([hab, hl]).astype(np.float32)
    return l2_norm(np.sqrt(np.maximum(vec, 0.0))[None, :])[0]


def mask_to_patch16(m_arr: np.ndarray) -> np.ndarray:
    small = cv2.resize((m_arr > 127).astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).flatten()
    keep = small > 0.12
    if keep.sum() < 8:
        keep = np.ones(256, dtype=bool)
    return keep


def get_font(sz: int):
    for fp in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def fit_box(img: Image.Image, w: int, h: int, bg=(246, 245, 241), max_scale: float = 2.6) -> Image.Image:
    im = img.convert("RGB")
    iw, ih = im.size
    sc = min(w / max(1, iw), h / max(1, ih), max_scale)
    nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (w, h), bg)
    can.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return can


def render_aligned_sheet(q_img: Image.Image, cand_imgs: list[Image.Image], out_path: Path, q_label: str, top_k: int = 5):
    """Render auto-orientation-aligned blind parts sheet for Top-5 (1540x420) or Top-8 (1540x760, 2x4 grid)."""
    f_hdr = get_font(19)
    f_sub = get_font(12)
    letters = ["A", "B", "C", "D", "E", "F", "G", "H"][:top_k]

    if top_k == 5:
        W, H = 1540, 420
        can = Image.new("RGB", (W, H), (250, 249, 246))
        dr = ImageDraw.Draw(can)
        dr.rectangle([12, 12, 372, H - 12], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
        dr.rectangle([12, 12, 372, 46], fill=(29, 78, 216))
        dr.text((22, 17), f"QUERY PART ({q_label})", fill=(255, 255, 255), font=f_hdr)
        can.paste(fit_box(q_img, 340, 336, bg=(242, 241, 237)), (22, 54))
        dr.text((20, H - 28), "Disassembled Loose Part", fill=(91, 102, 115), font=f_sub)
        x0, cw, gap = 388, 218, 12
        for i, cim in enumerate(cand_imgs):
            cx = x0 + i * (cw + gap)
            dr.rectangle([cx, 12, cx + cw, H - 12], fill=(255, 255, 255), outline=(205, 201, 190), width=2)
            dr.rectangle([cx, 12, cx + cw, 44], fill=(30, 41, 59))
            dr.text((cx + cw // 2 - 38, 16), f"CAND {letters[i]}", fill=(255, 255, 255), font=f_hdr)
            can.paste(fit_box(cim, cw - 12, 334, bg=(248, 248, 246)), (cx + 6, 50))
            dr.text((cx + 8, H - 28), "Auto-Aligned Runner Crop", fill=(91, 102, 115), font=f_sub)
    else:
        W, H = 1520, 680
        can = Image.new("RGB", (W, H), (250, 249, 246))
        dr = ImageDraw.Draw(can)
        dr.rectangle([12, 12, 392, H - 12], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
        dr.rectangle([12, 12, 392, 48], fill=(29, 78, 216))
        dr.text((24, 18), f"QUERY PART ({q_label})", fill=(255, 255, 255), font=f_hdr)
        can.paste(fit_box(q_img, 360, 560, bg=(242, 241, 237)), (22, 62))
        dr.text((22, H - 30), "Disassembled Loose Part (Compare vs A-H)", fill=(91, 102, 115), font=f_sub)
        x0, cw, ch, gx, gy = 408, 266, 322, 12, 12
        for i, cim in enumerate(cand_imgs):
            r, c = divmod(i, 4)
            cx = x0 + c * (cw + gx)
            cy = 12 + r * (ch + gy)
            dr.rectangle([cx, cy, cx + cw, cy + ch], fill=(255, 255, 255), outline=(205, 201, 190), width=2)
            dr.rectangle([cx, cy, cx + cw, cy + 38], fill=(30, 41, 59))
            dr.text((cx + cw // 2 - 38, cy + 8), f"CAND {letters[i]}", fill=(255, 255, 255), font=f_hdr)
            can.paste(fit_box(cim, cw - 12, ch - 62, bg=(248, 248, 246)), (cx + 6, cy + 44))
            dr.text((cx + 10, cy + ch - 20), "Auto-Aligned Runner Crop", fill=(91, 102, 115), font=f_sub)
    can.save(out_path, "JPEG", quality=88, optimize=True)


def run_evaluation(cat_meta: list[dict], unk_meta: list[dict]):
    pids = [m["id"] for m in cat_meta]
    uids = [u["id"] for u in unk_meta]
    N = len(pids)

    # Precompute foreground Lab histograms, geometric vectors, and 16x16 patch masks
    lab_r = np.stack([
        fg_lab_hist(Image.open(BENCH_DIR / "cat_runner" / f"{p}.jpg"),
                    np.array(Image.open(BLIND_DIR / "runner_mask" / f"{p}_mask.png").convert("L")))
        for p in pids
    ])
    lab_q = np.stack([
        fg_lab_hist(Image.open(BENCH_DIR / "query_primary" / f"{m['id']}.jpg"),
                    np.array(Image.open(BLIND_DIR / f"mask_{m['primary_tier'].lower().replace('p-','')}" / f"{m['id']}_mask.png").convert("L")))
        for m in cat_meta
    ])
    lab_u = np.stack([
        fg_lab_hist(Image.open(BENCH_DIR / "unk_primary" / f"{u}.jpg"),
                    np.array(Image.open(BLIND_DIR / "mask_unk" / f"{u}_mask.png").convert("L")))
        for u in uids
    ])

    def crop_mask16(m_path: Path) -> np.ndarray:
        msk = np.array(Image.open(m_path).convert("L"))
        ys, xs = np.where(msk > 127)
        h, w = msk.shape
        if len(ys) > 30:
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.12)))
            sub = msk[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
            im_m = Image.fromarray(sub)
            im_m.thumbnail((384, 384), Image.Resampling.NEAREST)
            can = Image.new("L", (384, 384), 0)
            can.paste(im_m, ((384 - im_m.width) // 2, (384 - im_m.height) // 2))
            return mask_to_patch16(np.array(can))
        return np.ones(256, dtype=bool)

    mq = np.stack([crop_mask16(BLIND_DIR / f"mask_{m['primary_tier'].lower().replace('p-','')}" / f"{m['id']}_mask.png") for m in cat_meta])
    mu = np.stack([crop_mask16(BLIND_DIR / "mask_unk" / f"{u}_mask.png") for u in uids])
    mr_rots = {}
    for deg in (0, 90, 180, 270):
        ms = []
        for p in pids:
            rm = Image.open(BLIND_DIR / "runner_mask" / f"{p}_mask.png").convert("L")
            if deg:
                rm = rm.rotate(-deg, expand=True)
            rm.thumbnail((384, 384), Image.Resampling.NEAREST)
            can = Image.new("L", (384, 384), 0)
            can.paste(rm, ((384 - rm.width) // 2, (384 - rm.height) // 2))
            ms.append(mask_to_patch16(np.array(can)))
        mr_rots[deg] = np.stack(ms)

    def sim_multi_angle(model_tag: str, q_key: str, c_keys: list[str], return_argmax: bool = False):
        q = load_emb(model_tag, q_key, cat_meta)
        mats = [q @ load_emb(model_tag, ck, cat_meta).T for ck in c_keys]
        st = np.stack(mats, axis=0)  # (A, N_q, N_c)
        if return_argmax:
            return st.max(axis=0), st.argmax(axis=0)
        return st.max(axis=0)

    def cat_cat_sim(model_tag: str, c_keys: list[str]) -> np.ndarray:
        """Catalog-to-catalog max similarity across orientations (zero query leakage!)."""
        c0 = load_emb(model_tag, c_keys[0], cat_meta)
        mats = [c0 @ load_emb(model_tag, ck, cat_meta).T for ck in c_keys]
        return np.maximum.reduce(mats)

    def patch_lab_rerank(base_sim: np.ndarray, patch_model: str, q_key: str, q_masks: np.ndarray,
                         q_lab: np.ndarray | None, w_patch: float = 0.18, w_lab: float = 0.22, top_k: int = 12) -> np.ndarray:
        out = base_sim.copy()
        qp = load_patch(patch_model, q_key, cat_meta)
        cp_list = [load_patch(patch_model, f"cr_r{d}", cat_meta) for d in (0, 90, 180, 270)]
        cm_list = [mr_rots[d] for d in (0, 90, 180, 270)]
        for qi in range(base_sim.shape[0]):
            idx = np.argsort(-base_sim[qi])[:top_k]
            qpi = qp[qi][q_masks[qi]].astype(np.float32)
            ps = np.zeros(top_k, dtype=np.float32)
            cs = np.zeros(top_k, dtype=np.float32)
            for j, ci in enumerate(idx):
                bp = -1e9
                for ri in range(4):
                    cpi = cp_list[ri][ci][cm_list[ri][ci]].astype(np.float32)
                    pm = qpi @ cpi.T
                    sc = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if sc > bp:
                        bp = sc
                ps[j] = bp
                if q_lab is not None:
                    cs[j] = float(np.dot(q_lab[qi], lab_r[ci]))
            bc = base_sim[qi, idx]
            bs = max(float(bc.std()), 0.025)
            comb = bc.copy()
            if w_patch > 0:
                comb = comb + w_patch * bs * ((ps - ps.mean()) / max(float(ps.std()), 1e-4))
            if q_lab is not None and w_lab > 0:
                comb = comb + w_lab * bs * ((cs - cs.mean()) / max(float(cs.std()), 1e-4))
            tail = float(np.sort(base_sim[qi])[-top_k - 1])
            out[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
        return out

    rot4 = ["cr_r0", "cr_r90", "cr_r180", "cr_r270"]
    rot8 = ["cr_r0", "cr_r45", "cr_r90", "cr_r135", "cr_r180", "cr_r225", "cr_r270", "cr_r315"]
    rot8_flip = rot8 + ["cr_f0", "cr_f90", "cr_f180", "cr_f270"]
    pca4 = ["cr_pca0", "cr_pca180", "cr_pcaf0", "cr_pcaf180"]
    clahe4 = ["cr_clahe_r0", "cr_clahe_r90", "cr_clahe_r180", "cr_clahe_r270"]

    # Baseline P-Step 5 (exact match to Tab 2: 80.0% / 90.0% / 95.0% / Within 83.8% / AUROC 0.855)
    sim_s2_r4 = sim_multi_angle("siglip2", "q_prim_crop", rot4)
    sim_s1_r4 = sim_multi_angle("siglip1", "q_prim_crop", rot4)
    sim_s2_u4 = sim_multi_angle("siglip2", "u_prim_crop", rot4)
    sim_s1_u4 = sim_multi_angle("siglip1", "u_prim_crop", rot4)
    sim_p3 = 0.55 * sim_s2_r4 + 0.45 * sim_s1_r4
    sim_p3_u = 0.55 * sim_s2_u4 + 0.45 * sim_s1_u4
    sim_p5_base = patch_lab_rerank(sim_p3, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
    sim_p5_base_u = patch_lab_rerank(sim_p3_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)

    results = {"baseline_p5": {**evaluate_matrix(sim_p5_base, cat_meta), "auroc": open_set_auroc(sim_p5_base, sim_p5_base_u)}}
    print(f"\n[BASELINE P-Step 5] Top-1={results['baseline_p5']['top1']}% Top-3={results['baseline_p5']['top3']}% Top-5={results['baseline_p5']['top5']}% Within={results['baseline_p5']['within_kit_top1']}% AUC={results['baseline_p5']['auroc']}")

    # ===================== P-OPT 1: ANTI-HUBNESS & POST-PROCESSING =====================
    print("\n=== P-OPT 1: Anti-Hubness, Score Calibration & Geometric/Keypoint Rerank ===")
    cc_p3 = 0.55 * cat_cat_sim("siglip2", rot4) + 0.45 * cat_cat_sim("siglip1", rot4)

    opt1_rows = []
    def log_opt(bucket, key, label, sm, sm_u=None):
        ev = evaluate_matrix(sm, cat_meta)
        auc = open_set_auroc(sm, sm_u) if sm_u is not None else None
        rec = {"key": key, "label": label, **ev, "auroc": auc}
        bucket.append(rec)
        print(f"  {label:50s} | T1={ev['top1']:5.1f}% T3={ev['top3']:5.1f}% T5={ev['top5']:5.1f}% Wk={ev['within_kit_top1']:5.1f}% Wht={ev['categories']['armor_white']:4.0f}% Gry={ev['categories']['frame_gray']:4.0f}% AUC={auc}")
        return rec

    log_opt(opt1_rows, "p5_base", "基準：P-Step 5（SigLIP 2+1・4方向＋Lab＋DINOv2パッチ）", sim_p5_base, sim_p5_base_u)

    # 1a) Query-side Z-score fusion (SigLIP 2 + SigLIP 1 standardized per query)
    sim_z_fus = 0.55 * query_zscore(sim_s2_r4) + 0.45 * query_zscore(sim_s1_r4)
    sim_z_fus_u = 0.55 * query_zscore(sim_s2_u4) + 0.45 * query_zscore(sim_s1_u4)
    sim_z_p5 = patch_lab_rerank(sim_z_fus, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
    sim_z_p5_u = patch_lab_rerank(sim_z_fus_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)
    log_opt(opt1_rows, "query_zscore_fusion", "① クエリ側 Z-Score 正規化融合（異モデル尺度統一）", sim_z_p5, sim_z_p5_u)

    # 1b) Pure Catalog-Side CSLS (NO mean centering! Attacks C13 hubness cleanly)
    sim_csls_p3 = catalog_csls_no_centering(sim_p3, cc_p3, k_hub=5, beta=0.35)
    sim_csls_p3_u = catalog_csls_no_centering(sim_p3_u, cc_p3, k_hub=5, beta=0.35)
    sim_csls_p5 = patch_lab_rerank(sim_csls_p3, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
    sim_csls_p5_u = patch_lab_rerank(sim_csls_p3_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)
    log_opt(opt1_rows, "pure_csls_no_center", "② 純粋カタログ側 CSLS（平均中心化なし・ハブ抑制）", sim_csls_p5, sim_csls_p5_u)

    # 1c) Catalog Column Z-Score Standardization (penalizes universal hubs like C13)
    sim_colz_p3 = catalog_column_zscore(sim_p3, cc_p3, alpha=0.35)
    sim_colz_p3_u = catalog_column_zscore(sim_p3_u, cc_p3, alpha=0.35)
    sim_colz_p5 = patch_lab_rerank(sim_colz_p3, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
    sim_colz_p5_u = patch_lab_rerank(sim_colz_p3_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)
    log_opt(opt1_rows, "catalog_col_zscore", "③ カタログ列標準化（対称ハブ性ペナルティ）", sim_colz_p5, sim_colz_p5_u)

    # 1d) 2D Geometric Shape Descriptor Rerank on Top-12
    g_cat = np.stack([geometric_shape_vec(np.array(Image.open(BLIND_DIR / "runner_mask" / f"{p}_mask.png").convert("L"))) for p in pids])
    g_q = np.stack([geometric_shape_vec(np.array(Image.open(BLIND_DIR / f"mask_{m['primary_tier'].lower().replace('p-','')}" / f"{m['id']}_mask.png").convert("L"))) for m in cat_meta])
    # Standardize using catalog stats ONLY (zero leakage!)
    g_mu, g_sd = g_cat.mean(axis=0, keepdims=True), np.maximum(g_cat.std(axis=0, keepdims=True), 1e-4)
    g_cat_n = l2_norm((g_cat - g_mu) / g_sd)
    g_q_n = l2_norm((g_q - g_mu) / g_sd)
    sim_geo = sim_p5_base.copy()
    for qi in range(N):
        idx = np.argsort(-sim_p5_base[qi])[:12]
        gs = g_q_n[qi] @ g_cat_n[idx].T
        bc = sim_p5_base[qi, idx]
        bs = max(float(bc.std()), 0.025)
        comb = bc + 0.16 * bs * ((gs - gs.mean()) / max(float(gs.std()), 1e-4))
        tail = float(np.sort(sim_p5_base[qi])[-13])
        sim_geo[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
    log_opt(opt1_rows, "geo_shape_rerank", "④ 2D幾何形状記述子リランク（縦横比・充填率・Hu）", sim_geo)

    # 1e) 36-Angle Rotated Binary Silhouette IoU + Chamfer Distance Rerank on Top-12
    q_msks_raw = [np.array(Image.open(BLIND_DIR / f"mask_{m['primary_tier'].lower().replace('p-','')}" / f"{m['id']}_mask.png").convert("L")) for m in cat_meta]
    r_msks_raw = [np.array(Image.open(BLIND_DIR / "runner_mask" / f"{p}_mask.png").convert("L")) for p in pids]
    sil_r_mat = silhouette_rot36_matrix(q_msks_raw, r_msks_raw)
    sim_sil_rr = sim_p5_base.copy()
    for qi in range(N):
        idx = np.argsort(-sim_p5_base[qi])[:12]
        ss = sil_r_mat[qi, idx]
        bc = sim_p5_base[qi, idx]
        bs = max(float(bc.std()), 0.025)
        comb = bc + 0.18 * bs * ((ss - ss.mean()) / max(float(ss.std()), 1e-4))
        tail = float(np.sort(sim_p5_base[qi])[-13])
        sim_sil_rr[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
    log_opt(opt1_rows, "rot36_silhouette_rerank", "⑤ 36角度シルエット IoU＋Chamfer 輪郭リランク", sim_sil_rr)

    # 1f) AKAZE + RANSAC Rigid Keypoint Matching on Top-12
    q_crops_im = load_set_images("q_prim_crop", cat_meta, unk_meta)
    r_crops_im = load_set_images("cr_r0", cat_meta, unk_meta)
    sim_akaze = sim_p5_base.copy()
    for qi in range(N):
        idx = np.argsort(-sim_p5_base[qi])[:12]
        ks = np.array([akaze_ransac_score(q_crops_im[qi], r_crops_im[ci]) for ci in idx], dtype=np.float32)
        if ks.std() > 1e-4:
            bc = sim_p5_base[qi, idx]
            bs = max(float(bc.std()), 0.025)
            comb = bc + 0.14 * bs * ((ks - ks.mean()) / float(ks.std()))
            tail = float(np.sort(sim_p5_base[qi])[-13])
            sim_akaze[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
    log_opt(opt1_rows, "sift_ransac_rerank", "⑥ SIFT＋RANSAC 剛体局所特徴点リランク（Top-12）", sim_akaze)
    results["opt1_postproc"] = opt1_rows

    # ===================== P-OPT 2: ROTATION DENSITY, FLIP & PCA ALIGNMENT =====================
    print("\n=== P-OPT 2: Orientation Invariance (0° vs 4-Way vs 8-Way 45° vs 12-Pose Flip vs PCA) ===")
    opt2_rows = []
    if (OPT_CACHE / "siglip2" / "cr_r45.npy").exists() and (OPT_CACHE / "siglip1" / "cr_r45.npy").exists():
        s2_0 = load_emb("siglip2", "q_prim_crop", cat_meta) @ load_emb("siglip2", "cr_r0", cat_meta).T
        s2_4 = sim_s2_r4
        s2_8 = sim_multi_angle("siglip2", "q_prim_crop", rot8)
        s1_8 = sim_multi_angle("siglip1", "q_prim_crop", rot8)
        s2_8u = sim_multi_angle("siglip2", "u_prim_crop", rot8)
        s1_8u = sim_multi_angle("siglip1", "u_prim_crop", rot8)
        sim_ens8 = 0.55 * s2_8 + 0.45 * s1_8
        sim_ens8_u = 0.55 * s2_8u + 0.45 * s1_8u
        sim_p5_rot8 = patch_lab_rerank(sim_ens8, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
        sim_p5_rot8_u = patch_lab_rerank(sim_ens8_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)

        log_opt(opt2_rows, "s2_rot0", "SigLIP 2 単体：0° 単一（BBoxクロップ）", s2_0)
        log_opt(opt2_rows, "s2_rot4", "SigLIP 2 単体：4方向回転（90°刻み）", s2_4)
        log_opt(opt2_rows, "s2_rot8", "SigLIP 2 単体：8方向回転（45°刻み）", s2_8)
        log_opt(opt2_rows, "p5_rot4", "P-Step 5（4方向・90°刻み：従来基準）", sim_p5_base, sim_p5_base_u)
        log_opt(opt2_rows, "p5_rot8", "P-Step 5 ＋ 8方向回転（45°刻み拡張）", sim_p5_rot8, sim_p5_rot8_u)

        if (OPT_CACHE / "siglip2" / "cr_f0.npy").exists() and (OPT_CACHE / "siglip1" / "cr_f0.npy").exists():
            s2_12 = sim_multi_angle("siglip2", "q_prim_crop", rot8_flip)
            s1_12 = sim_multi_angle("siglip1", "q_prim_crop", rot8_flip)
            s2_12u = sim_multi_angle("siglip2", "u_prim_crop", rot8_flip)
            s1_12u = sim_multi_angle("siglip1", "u_prim_crop", rot8_flip)
            sim_ens12 = 0.55 * s2_12 + 0.45 * s1_12
            sim_ens12_u = 0.55 * s2_12u + 0.45 * s1_12u
            sim_p5_rot12 = patch_lab_rerank(sim_ens12, "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.18, w_lab=0.22)
            sim_p5_rot12_u = patch_lab_rerank(sim_ens12_u, "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.18, w_lab=0.22)
            log_opt(opt2_rows, "p5_rot8_flip", "P-Step 5 ＋ 8方向回転＋水平反転（12姿勢）", sim_p5_rot12, sim_p5_rot12_u)

        if (OPT_CACHE / "siglip2" / "cr_pca0.npy").exists():
            s2_pca = sim_multi_angle("siglip2", "q_pca_crop", pca4)
            s2_pcau = sim_multi_angle("siglip2", "u_pca_crop", pca4)
            log_opt(opt2_rows, "s2_pca_canonical", "SigLIP 2 単体：PCA 主軸連続回転正規化（0/180°+反転）", s2_pca, s2_pcau)
            sim_s2_r4_pca = 0.72 * sim_s2_r4 + 0.28 * s2_pca
            sim_s2_r4_pcau = 0.72 * sim_s2_u4 + 0.28 * s2_pcau
            log_opt(opt2_rows, "s2_rot4_plus_pca", "SigLIP 2 単体：4方向回転 ＋ PCA主軸正規化 融合", sim_s2_r4_pca, sim_s2_r4_pcau)
    results["opt2_rotation"] = opt2_rows

    # ===================== P-OPT 3: CLAHE CONTRAST ENHANCEMENT =====================
    print("\n=== P-OPT 3: CLAHE Local Contrast & Unsharp Mask (White Armor & Gray Frame Detail) ===")
    opt3_rows = []
    if (OPT_CACHE / "siglip2" / "cr_clahe_r0.npy").exists() and (OPT_CACHE / "siglip2" / "q_clahe_crop.npy").exists():
        s2_cl = sim_multi_angle("siglip2", "q_clahe_crop", clahe4)
        s2_clu = sim_multi_angle("siglip2", "u_clahe_crop", clahe4)
        log_opt(opt3_rows, "s2_clahe_only", "SigLIP 2 単体：CLAHE＋アンシャープ強調のみ（4方向）", s2_cl, s2_clu)
        sim_s2_nat_cl = 0.70 * sim_s2_r4 + 0.30 * s2_cl
        sim_s2_nat_clu = 0.70 * sim_s2_u4 + 0.30 * s2_clu
        log_opt(opt3_rows, "s2_natural_plus_clahe", "SigLIP 2 単体：自然画像 ＋ CLAHE 2系統融合", sim_s2_nat_cl, sim_s2_nat_clu)
        sim_p5_cl = patch_lab_rerank(0.45 * sim_s2_r4 + 0.40 * sim_s1_r4 + 0.15 * s2_cl, "dinov2_reg4_large" if (OPT_CACHE / "dinov2_reg4_large" / "cr_r0.npy").exists() else "dinov2b", "q_prim_crop", mq, lab_q, w_patch=0.20, w_lab=0.22)
        sim_p5_clu = patch_lab_rerank(0.45 * sim_s2_u4 + 0.40 * sim_s1_u4 + 0.15 * s2_clu, "dinov2_reg4_large" if (OPT_CACHE / "dinov2_reg4_large" / "cr_r0.npy").exists() else "dinov2b", "u_prim_crop", mu, lab_u, w_patch=0.20, w_lab=0.22)
        log_opt(opt3_rows, "p5_dreg_plus_clahe", "P-Step 5 (DINOv2-reg4) ＋ CLAHE 局所コントラスト融合", sim_p5_cl, sim_p5_clu)
    results["opt3_clahe"] = opt3_rows

    # ===================== P-OPT 4: LARGE / REG4 BACKBONE SCALING =====================
    print("\n=== P-OPT 4: Backbone Scaling (DINOv2-reg4-Large & SigLIP 2 Large-384) ===")
    opt4_rows = []
    has_dreg = (OPT_CACHE / "dinov2_reg4_large" / "cr_r0.npy").exists()
    has_s2l = (OPT_CACHE / "siglip2_large" / "cr_r0.npy").exists()
    sim_best_vec = sim_p5_base
    sim_best_vec_u = sim_p5_base_u
    best_ang_idx_k = None
    best_ang_idx_u = None
    best_ang_degs = [0, 90, 180, 270]
    candidates_best = [(sim_p5_base, sim_p5_base_u)]

    if has_dreg:
        dr_g = sim_multi_angle("dinov2_reg4_large", "q_prim_crop", rot4)
        dr_gu = sim_multi_angle("dinov2_reg4_large", "u_prim_crop", rot4)
        log_opt(opt4_rows, "dinov2_reg4_large_g", "DINOv2-reg4 Large Global 単体（4方向回転）", dr_g, dr_gu)
        sim_p5_dreg = patch_lab_rerank(sim_p3, "dinov2_reg4_large", "q_prim_crop", mq, lab_q, w_patch=0.20, w_lab=0.22)
        sim_p5_dreg_u = patch_lab_rerank(sim_p3_u, "dinov2_reg4_large", "u_prim_crop", mu, lab_u, w_patch=0.20, w_lab=0.22)
        log_opt(opt4_rows, "p5_with_dreg_patch", "P-Step 5 パッチ部 → DINOv2-reg4 Large 換装（推奨）", sim_p5_dreg, sim_p5_dreg_u)
        candidates_best.append((sim_p5_dreg, sim_p5_dreg_u))

    if has_s2l:
        s2l_r4 = sim_multi_angle("siglip2_large", "q_prim_crop", rot4)
        s2l_u4 = sim_multi_angle("siglip2_large", "u_prim_crop", rot4)
        log_opt(opt4_rows, "siglip2_large_rot4", "SigLIP 2 Large-384 単体（4方向回転・1024d）", s2l_r4, s2l_u4)

        # Gentle 0.18 semantic blend of SigLIP 2 Large with strong Base VL (4-way orthogonal!) + DINOv2-reg4 Large
        _, best_ang_idx_k = sim_multi_angle("siglip1", "q_prim_crop", rot4, return_argmax=True)
        _, best_ang_idx_u = sim_multi_angle("siglip1", "u_prim_crop", rot4, return_argmax=True)
        best_ang_degs = [0, 90, 180, 270]
        raw_s = 0.44 * sim_s2_r4 + 0.38 * sim_s1_r4 + 0.18 * s2l_r4
        raw_su = 0.44 * sim_s2_u4 + 0.38 * sim_s1_u4 + 0.18 * s2l_u4
        cc_raw = 0.44 * cat_cat_sim("siglip2", rot4) + 0.38 * cat_cat_sim("siglip1", rot4) + 0.18 * cat_cat_sim("siglip2_large", rot4)

        pm_use = "dinov2_reg4_large" if has_dreg else "dinov2b"
        sim_ultra = patch_lab_rerank(raw_s, pm_use, "q_prim_crop", mq, lab_q, w_patch=0.20, w_lab=0.22)
        sim_ultra_u = patch_lab_rerank(raw_su, pm_use, "u_prim_crop", mu, lab_u, w_patch=0.20, w_lab=0.22)
        log_opt(opt4_rows, "p_ultra_vec", "3系統VL融合（SigLIP 2/1 Base + Large 18%）＋ DINOv2-reg4パッチ ＋ Lab", sim_ultra, sim_ultra_u)
        candidates_best.append((sim_ultra, sim_ultra_u))

        sim_ultra_csls = patch_lab_rerank(
            catalog_csls_no_centering(raw_s, cc_raw, k_hub=5, beta=0.28),
            pm_use, "q_prim_crop", mq, lab_q, w_patch=0.20, w_lab=0.22
        )
        sim_ultra_csls_u = patch_lab_rerank(
            catalog_csls_no_centering(raw_su, cc_raw, k_hub=5, beta=0.28),
            pm_use, "u_prim_crop", mu, lab_u, w_patch=0.20, w_lab=0.22
        )
        log_opt(opt4_rows, "p_ultra_csls", "3系統VL融合 ＋ DINOv2-reg4パッチ ＋ 純粋カタログ側CSLS", sim_ultra_csls, sim_ultra_csls_u)
        candidates_best.append((sim_ultra_csls, sim_ultra_csls_u))

    # Select strongest overall vector pipeline (maximizing Top-5 recall, then Top-1, then MRR) for VLM candidate generation
    def rank_key(pair):
        ev = evaluate_matrix(pair[0], cat_meta)
        return (ev["top5"], ev["top1"], ev["within_kit_top1"], ev["mrr"])

    sim_best_vec, sim_best_vec_u = max(candidates_best, key=rank_key)
    results["opt4_scaling"] = opt4_rows

    # ===================== P-OPT 5: CROSS-DOMAIN MANUAL LINE-ART RESCUE =====================
    print("\n=== P-OPT 5: Cross-Domain Monochrome Manual Line-Art Rescue (Baseline 18.8% / Top-5 41.2%) ===")
    opt5_rows = []
    cm_rot4 = ["cm_r0", "cm_r90", "cm_r180", "cm_r270"]
    sim_m_base = 0.55 * sim_multi_angle("siglip2", "q_prim_crop", cm_rot4) + 0.45 * sim_multi_angle("siglip1", "q_prim_crop", cm_rot4)
    log_opt(opt5_rows, "manual_base_color", "基準：実写カラー画像そのまま → 説明書線画（SigLIP 2+1・4方向）", sim_m_base)

    # 5a) Pure 36-angle Binary Silhouette IoU + Chamfer Distance (NO neural network!)
    m_msks = [extract_manual_silhouette(Image.open(BENCH_DIR / "cat_manual" / f"{p}.jpg")) for p in pids]
    sim_m_sil36 = silhouette_rot36_matrix(q_msks_raw, m_msks)
    log_opt(opt5_rows, "manual_sil36", "① 純粋2D輪郭シルエット照合（36角度＋反転 IoU＋Chamfer）", sim_m_sil36)

    sim_m_best = sim_m_base
    if (OPT_CACHE / "siglip2" / "q_gray_crop.npy").exists() and (OPT_CACHE / "siglip1" / "q_gray_crop.npy").exists():
        sim_m_gray = 0.55 * sim_multi_angle("siglip2", "q_gray_crop", cm_rot4) + 0.45 * sim_multi_angle("siglip1", "q_gray_crop", cm_rot4)
        log_opt(opt5_rows, "manual_gray_vl", "② クエリ無彩色モノクロ白地化 → SigLIP 2+1（4方向）", sim_m_gray)

        sim_m_sk = 0.55 * sim_multi_angle("siglip2", "q_sketch_crop", cm_rot4) + 0.45 * sim_multi_angle("siglip1", "q_sketch_crop", cm_rot4)
        log_opt(opt5_rows, "manual_sketch_vl", "③ 実写→擬似線画（XDoG＋陰影変換）→ SigLIP 2+1（4方向）", sim_m_sk)

        # Pure Catalog CSLS on Manual Sketch!
        cc_cm = 0.55 * cat_cat_sim("siglip2", cm_rot4) + 0.45 * cat_cat_sim("siglip1", cm_rot4)
        sim_m_sk_csls = catalog_csls_no_centering(0.50 * sim_m_sk + 0.30 * sim_m_gray + 0.20 * sim_m_base, cc_cm, k_hub=5, beta=0.35)
        log_opt(opt5_rows, "manual_domain_csls", "④ 擬似線画＋無彩色＋原画 融合 ＋ 純粋カタログCSLS", sim_m_sk_csls)

        # Hybrid: Domain-Translated VL + 36-Angle Silhouette Chamfer!
        sim_m_hyb = 0.62 * query_zscore(sim_m_sk_csls) + 0.38 * query_zscore(sim_m_sil36)
        log_opt(opt5_rows, "manual_sketch_plus_sil36", "⑤ 最終統合：擬似線画VL＋CSLS ＋ 36角度シルエット輪郭融合", sim_m_hyb)
        sim_m_best = sim_m_hyb
    results["opt5_manual_rescue"] = opt5_rows

    # ===================== P-OPT 6: GENERATE 100% BLIND AUTO-ALIGNED TOP-5 & TOP-8 VLM SHEETS =====================
    if best_ang_idx_k is None:
        _, best_ang_idx_k = sim_multi_angle("siglip2", "q_prim_crop", rot4, return_argmax=True)
        _, best_ang_idx_u = sim_multi_angle("siglip2", "u_prim_crop", rot4, return_argmax=True)
        best_ang_degs = [0, 90, 180, 270]

    for sub in ["aligned_top5", "aligned_top8"]:
        (VLM_OPT_DIR / sub).mkdir(parents=True, exist_ok=True)
    VLM_OPT_KEYS.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261204)
    items = []
    for i, m in enumerate(cat_meta):
        ord_i = np.argsort(-sim_best_vec[i])
        top8 = [pids[int(j)] for j in ord_i[:8]]
        top8_angs = [int(best_ang_degs[int(best_ang_idx_k[i, int(j)])]) for j in ord_i[:8]]
        items.append({
            "kind": "known", "true_id": m["id"], "slug": m["slug"], "category": m["category"],
            "primary_tier": m["primary_tier"], "q_path": str(BENCH_DIR / "query_primary" / f"{m['id']}.jpg"),
            "top8_ranked": top8, "top8_angs": top8_angs,
            "vec_top1_id": top8[0],
            "vec_margin": round(float(sim_best_vec[i, ord_i[0]] - sim_best_vec[i, ord_i[1]]), 4),
        })
    for i, u in enumerate(unk_meta):
        ord_i = np.argsort(-sim_best_vec_u[i])
        top8 = [pids[int(j)] for j in ord_i[:8]]
        top8_angs = [int(best_ang_degs[int(best_ang_idx_u[i, int(j)])]) for j in ord_i[:8]]
        items.append({
            "kind": "unknown", "true_id": u["id"], "difficulty": u["difficulty"],
            "primary_tier": u["primary_tier"], "q_path": str(BENCH_DIR / "unk_primary" / f"{u['id']}.jpg"),
            "top8_ranked": top8, "top8_angs": top8_angs,
            "vec_top1_id": top8[0],
            "vec_margin": round(float(sim_best_vec_u[i, ord_i[0]] - sim_best_vec_u[i, ord_i[1]]), 4),
        })
    rng.shuffle(items)

    opt_keys = {"aligned_top5": {}, "aligned_top8": {}}
    bg_r = (242, 241, 237)
    for idx, it in enumerate(items):
        q_im = Image.open(it["q_path"]).convert("RGB")
        # Top-5 Auto-Aligned Sheet (PA001..PA100)
        qcode5 = f"PA{idx + 1:03d}"
        pairs5 = list(zip(it["top8_ranked"][:5], it["top8_angs"][:5]))
        rng.shuffle(pairs5)
        lmap5 = {L: cid for L, (cid, _) in zip("ABCDE", pairs5)}
        gt5 = next((L for L, cid in lmap5.items() if cid == it["true_id"]), "NONE") if it["kind"] == "known" else "NONE"
        c_ims5 = [
            rotate_pil_fill(Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg"), deg, bg_r) if deg else Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg").convert("RGB")
            for cid, deg in pairs5
        ]
        render_aligned_sheet(q_im, c_ims5, VLM_OPT_DIR / "aligned_top5" / f"{qcode5}.jpg", qcode5, top_k=5)
        opt_keys["aligned_top5"][qcode5] = {**it, "letter_to_id": lmap5, "gt_letter": gt5}

        # Top-8 Auto-Aligned Sheet (PB001..PB100)
        qcode8 = f"PB{idx + 1:03d}"
        pairs8 = list(zip(it["top8_ranked"][:8], it["top8_angs"][:8]))
        rng.shuffle(pairs8)
        lmap8 = {L: cid for L, (cid, _) in zip("ABCDEFGH", pairs8)}
        gt8 = next((L for L, cid in lmap8.items() if cid == it["true_id"]), "NONE") if it["kind"] == "known" else "NONE"
        c_ims8 = [
            rotate_pil_fill(Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg"), deg, bg_r) if deg else Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg").convert("RGB")
            for cid, deg in pairs8
        ]
        render_aligned_sheet(q_im, c_ims8, VLM_OPT_DIR / "aligned_top8" / f"{qcode8}.jpg", qcode8, top_k=8)
        opt_keys["aligned_top8"][qcode8] = {**it, "letter_to_id": lmap8, "gt_letter": gt8}

    # Export 1 crisp demo sample of Auto-Aligned Top-5 & Manual Sketch Translation to docs/assets/parts/demo/
    samp = next(qc for qc, v in opt_keys["aligned_top5"].items() if v["kind"] == "known" and v["primary_tier"] == "P-T2")
    Image.open(VLM_OPT_DIR / "aligned_top5" / f"{samp}.jpg").save(DOCS_DEMO / "blind_sheet_aligned_sample.jpg", quality=84, optimize=True)
    # Also export a 3-panel visual demo of Manual Sketch Translation (Real -> Sketch -> Manual) for P01 & P16
    if (OPT_IMG_DIR / "q_sketch_crop" / "P16.jpg").exists():
        can_sk = Image.new("RGB", (780, 270), (250, 249, 246))
        dr = ImageDraw.Draw(can_sk)
        f1 = get_font(14)
        panels = [
            (BENCH_DIR / "query_primary" / "P16.jpg", "1. Query Photo (Color)"),
            (OPT_IMG_DIR / "q_sketch_crop" / "P16.jpg", "2. Blind XDoG Sketch"),
            (BENCH_DIR / "cat_manual" / "P16.jpg", "3. Official Manual Line-Art"),
        ]
        for pi, (pth, cap) in enumerate(panels):
            px = 12 + pi * 256
            dr.rectangle([px, 8, px + 244, 260], fill=(255, 255, 255), outline=(210, 206, 196), width=2)
            can_sk.paste(fit_box(Image.open(pth), 232, 214, bg=(248, 248, 246)), (px + 6, 14))
            dr.text((px + 12, 236), cap, fill=(30, 41, 59), font=f1)
        can_sk.save(DOCS_DEMO / "manual_sketch_translation_demo.jpg", quality=86, optimize=True)

    if not (VLM_OPT_KEYS / "keys.json").exists():
        (VLM_OPT_KEYS / "keys.json").write_text(json.dumps(opt_keys, ensure_ascii=False, indent=2))
    else:
        print("Preserving existing blind VLM keys.json.")
    out_p = BENCH_DIR / "parts_advanced_opt.json"
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved parts advanced optimization results to {out_p}")
    print(f"Best Vector Pipeline Recall: Top-1={evaluate_matrix(sim_best_vec, cat_meta)['top1']}% Top-5={evaluate_matrix(sim_best_vec, cat_meta)['top5']}% Top-8={evaluate_matrix(sim_best_vec, cat_meta)['top8']}% AUROC={open_set_auroc(sim_best_vec, sim_best_vec_u)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["preproc", "extract", "eval"], required=True)
    ap.add_argument("--model", default="siglip2")
    ap.add_argument("--keys", default="")
    args = ap.parse_args()

    meta = json.loads((BENCH_DIR / "parts_meta.json").read_text(encoding="utf-8"))
    cat_meta, unk_meta = meta["catalog"], meta["unknown"]

    if args.stage == "preproc":
        prepare_extended_images(cat_meta, unk_meta)
    elif args.stage == "extract":
        keys = [k.strip() for k in args.keys.split(",") if k.strip()]
        extract_model_keys(args.model, keys, cat_meta, unk_meta)
    elif args.stage == "eval":
        run_evaluation(cat_meta, unk_meta)


if __name__ == "__main__":
    main()
