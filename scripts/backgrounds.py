#!/usr/bin/env python3
"""Realistic real-world background & smartphone capture simulation for Gunpla evaluation queries."""
import math
import random
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

REAL_BG_DIR = Path("/home/antigravity/gunpla-id-benchmark/data/real_bgs")


def ri(rng, a, b):
    return int(rng.integers(a, b))


def make_full_cutting_mat_bg(w, h, rng):
    """Full-width green hobby cutting mat on desk with realistic perspective grid (no black edges)."""
    horizon = int(h * rng.uniform(0.28, 0.42))
    # Draw wide grid plane
    S = max(w, h) * 3
    base_r, base_g, base_b = ri(rng, 22, 42), ri(rng, 82, 114), ri(rng, 62, 88)
    mat = np.full((S, S, 3), (base_r, base_g, base_b), dtype=np.uint8)
    noise = rng.normal(0, 5, mat.shape)
    mat = np.clip(mat.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    step = ri(rng, 52, 74)
    line_col = (min(255, base_r + 125), min(255, base_g + 100), min(255, base_b + 105))
    for x in range(0, S, step):
        cv2.line(mat, (x, 0), (x, S), line_col, 2 if (x // step) % 5 == 0 else 1, cv2.LINE_AA)
    for y in range(0, S, step):
        cv2.line(mat, (0, y), (S, y), line_col, 2 if (y // step) % 5 == 0 else 1, cv2.LINE_AA)

    # Wide perspective transform covering 100% of lower frame width
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    dst = np.float32([[-w * 0.4, horizon], [w * 1.4, horizon], [w * 2.2, h], [-w * 1.2, h]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(mat, M, (w, h))

    # Real room bokeh behind horizon if available, else warm soft wall
    real_files = sorted(REAL_BG_DIR.glob("bg_*.jpg"))
    if real_files:
        bg_photo = Image.open(real_files[ri(rng, 0, len(real_files))]).convert("RGB")
        bg_photo = bg_photo.resize((w, h), Image.LANCZOS).filter(ImageFilter.GaussianBlur(8))
        out = np.array(bg_photo)
    else:
        out = np.full((h, w, 3), (200, 195, 185), dtype=np.uint8)

    out[horizon:, :] = warped[horizon:, :]
    # Subtle depth-of-field blur near horizon
    blurred = cv2.GaussianBlur(out, (11, 11), 0)
    alpha = np.clip((np.arange(h)[:, None] - horizon * 0.85) / (h * 0.25), 0, 1).astype(np.float32)
    out = (out * alpha[:, :, None] + blurred * (1 - alpha[:, :, None])).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def pick_real_photo_bg(w, h, rng, py_rng, hard_mode=False):
    """Randomly crop & apply natural camera bokeh to a real Wikimedia indoor/desk/shelf photo."""
    real_files = sorted(REAL_BG_DIR.glob("bg_*.jpg"))
    if not real_files:
        return make_full_cutting_mat_bg(w, h, rng), "cutting_mat"

    chosen = py_rng.choice(real_files)
    im = Image.open(chosen).convert("RGB")
    if py_rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)

    # Random crop preserving target aspect ratio (cover)
    target_ar = w / h
    cur_ar = im.width / im.height
    if cur_ar > target_ar:
        crop_h = im.height
        crop_w = int(crop_h * target_ar)
    else:
        crop_w = im.width
        crop_h = int(crop_w / target_ar)
    # Optional slight zoom into background detail (0.75..1.0)
    zoom = py_rng.uniform(0.72, 1.0)
    cw, ch = max(120, int(crop_w * zoom)), max(120, int(crop_h * zoom))
    x0 = py_rng.randint(0, max(0, im.width - cw))
    y0 = py_rng.randint(0, max(0, im.height - ch))
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.LANCZOS)

    # Realistic shallow depth-of-field blur (hard mode has sharper cluttered background distractors!)
    blur_r = py_rng.uniform(2.0, 4.5) if not hard_mode else py_rng.uniform(0.8, 2.5)
    im = im.filter(ImageFilter.GaussianBlur(blur_r))
    return im, f"real_photo:{chosen.name}"


def composite_in_the_wild(fg_rgba: Image.Image, seed: int, hard_mode: bool = False) -> tuple[Image.Image, dict]:
    """Composite a cleanly segmented RGBA Gunpla onto a real-world scene with smartphone perturbations."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # Clean alpha: boost interior opacity so white armor is never semi-transparent
    arr_fg = np.array(fg_rgba.convert("RGBA"))
    a = arr_fg[:, :, 3]
    # Snap strong foreground (>90) to 255, drop weak halo (<25) to 0
    a_clean = np.where(a > 90, 255, np.where(a < 25, 0, ((a - 25) / 65.0 * 255).astype(np.uint8))).astype(np.uint8)
    arr_fg[:, :, 3] = a_clean
    fg_rgba = Image.fromarray(arr_fg, mode="RGBA")

    ys, xs = np.where(a_clean > 128)
    if len(ys) < 100:
        return fg_rgba.convert("RGB"), {"bg_type": "fallback"}
    y0, y1 = max(0, int(ys.min()) - 2), min(a_clean.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 2), min(a_clean.shape[1], int(xs.max()) + 2)
    fg = fg_rgba.crop((x0, y0, x1, y1))

    out_w, out_h = (480, 600) if not hard_mode else (420, 520)

    if py_rng.random() < 0.22:
        bg_img = make_full_cutting_mat_bg(out_w, out_h, rng)
        bg_label = "cutting_mat"
    else:
        bg_img, bg_label = pick_real_photo_bg(out_w, out_h, rng, py_rng, hard_mode=hard_mode)

    # Handheld tilt
    angle = py_rng.uniform(-7.5, 7.5) if not hard_mode else py_rng.uniform(-14.0, 14.0)
    fg_rot = fg.rotate(angle, resample=Image.BICUBIC, expand=True)

    # Framing scale
    scale_target = py_rng.uniform(0.60, 0.84) if not hard_mode else py_rng.uniform(0.48, 0.88)
    fw, fh = fg_rot.size
    ratio = min((out_w * scale_target) / fw, (out_h * scale_target) / fh)
    nw, nh = max(32, int(fw * ratio)), max(32, int(fh * ratio))
    fg_resized = fg_rot.resize((nw, nh), Image.LANCZOS)

    if not hard_mode:
        px = int((out_w - nw) * py_rng.uniform(0.22, 0.78))
        py = int((out_h - nh) * py_rng.uniform(0.25, 0.78))
    else:
        px = int((out_w - nw) * py_rng.uniform(0.08, 0.92))
        py = int((out_h - nh) * py_rng.uniform(0.12, 0.88))
        if py_rng.random() < 0.35:
            py += int(nh * 0.14)  # Partial lower-body clip

    # Natural contact shadow under Gunpla
    shadow_layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    sx0 = max(0, px + int(nw * 0.14))
    sx1 = min(out_w, px + int(nw * 0.86))
    sy_c = min(out_h - 6, py + nh - int(nh * 0.04))
    sh_draw.ellipse([sx0, sy_c - 12, sx1, sy_c + 16], fill=(12, 12, 16, 105))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(12))

    # Subtle ambient color harmonization toward background tone (20% tint match)
    bg_mean = np.array(bg_img, dtype=np.float32).mean(axis=(0, 1))
    bg_tint = bg_mean / max(1.0, bg_mean.mean())
    fg_arr = np.array(fg_resized, dtype=np.float32)
    fg_arr[:, :, :3] *= (0.82 + 0.18 * bg_tint[None, None, :])
    fg_harmonized = Image.fromarray(np.clip(fg_arr, 0, 255).astype(np.uint8), mode="RGBA")

    canvas = bg_img.convert("RGBA")
    canvas = Image.alpha_composite(canvas, shadow_layer)
    fg_layer = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    fg_layer.paste(fg_harmonized, (px, py))
    r_c, g_c, b_c, a_c = fg_layer.split()
    a_c = a_c.filter(ImageFilter.GaussianBlur(0.5))
    fg_layer = Image.merge("RGBA", (r_c, g_c, b_c, a_c))
    composed = Image.alpha_composite(canvas, fg_layer).convert("RGB")

    # Unified smartphone white balance / exposure
    wb_mode = py_rng.choice(["warm", "cool", "dim", "bright"])
    r_mul, g_mul, b_mul = 1.0, 1.0, 1.0
    if wb_mode == "warm":
        r_mul, g_mul, b_mul = py_rng.uniform(1.06, 1.15), py_rng.uniform(0.98, 1.04), py_rng.uniform(0.84, 0.93)
    elif wb_mode == "cool":
        r_mul, g_mul, b_mul = py_rng.uniform(0.88, 0.96), py_rng.uniform(0.99, 1.04), py_rng.uniform(1.05, 1.14)
    elif wb_mode == "dim":
        k = py_rng.uniform(0.74, 0.88) if not hard_mode else py_rng.uniform(0.55, 0.78)
        r_mul = g_mul = b_mul = k
    else:
        k = py_rng.uniform(1.04, 1.13)
        r_mul = g_mul = b_mul = k

    arr = np.array(composed, dtype=np.float32)
    arr[:, :, 0] *= r_mul
    arr[:, :, 1] *= g_mul
    arr[:, :, 2] *= b_mul

    if hard_mode:
        # Directional window glare / uneven lighting + sensor noise + handheld blur + low-res SNS recompression
        gx = np.linspace(py_rng.uniform(0.72, 0.94), py_rng.uniform(1.06, 1.30), out_w)[None, :]
        gy = np.linspace(py_rng.uniform(1.08, 1.24), py_rng.uniform(0.76, 0.95), out_h)[:, None]
        if py_rng.random() < 0.5:
            gx = gx[:, ::-1]
        arr = arr * (gx * gy)[:, :, None]
        arr += rng.normal(0, py_rng.uniform(5.0, 10.0), arr.shape)
        composed = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        composed = composed.filter(ImageFilter.GaussianBlur(py_rng.uniform(0.7, 1.4)))
        low_w = py_rng.randint(230, 310)
        low_h = int(low_w * out_h / out_w)
        composed = composed.resize((low_w, low_h), Image.BILINEAR).resize((out_w, out_h), Image.BICUBIC)
    else:
        arr += rng.normal(0, py_rng.uniform(2.0, 4.0), arr.shape)
        composed = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    meta = {
        "bg_type": bg_label,
        "wb_mode": wb_mode,
        "angle_deg": round(angle, 1),
        "scale": round(scale_target, 2),
        "hard_mode": hard_mode,
    }
    return composed, meta
