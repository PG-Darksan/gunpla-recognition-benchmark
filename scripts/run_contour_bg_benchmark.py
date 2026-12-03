#!/usr/bin/env python3
"""
Contour-Emphasized + Surrounding Background Benchmark (Embedding Models + Step 7 Integration).
Compares 5 'Contour-Emphasized with Background' treatments against Raw, Pixel Cutout (rembg),
and BBox Crop across all 5 vision backbones (SigLIP 2, SigLIP 1, CLIP-B/16, DINOv2-S, DINOv2-B),
plus both-side catalog contour matching and Step 7 pipeline integration/fusion.
"""
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rembg import new_session, remove
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "embeddings_cache"
CONTOUR_DIR = DATA_DIR / "contour_bg"
CONTOUR_CACHE = CACHE_DIR / "contour_bg_embs"
CONTOUR_DIR.mkdir(parents=True, exist_ok=True)
CONTOUR_CACHE.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)

VARIANTS = [
    "contour_line",    # Red outer silhouette contour + 100% original background
    "bbox_overlay",    # Red bounding box overlay + 100% original background
    "contour_dim_bg",  # Red outer contour + dimmed/softly blurred visible background
    "dim_bg_noline",   # Clean subject separation + dimmed/softly blurred visible background (no colored ink)
    "optical_halo",    # Natural dark outer shadow halo + subject edge sharpening + 100% original background
]


def l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def fast_studio_mask(img: Image.Image) -> np.ndarray | None:
    arr = np.array(img.convert("RGB"))
    h, w, _ = arr.shape
    corners = np.concatenate([
        arr[0:10, 0:10].reshape(-1, 3),
        arr[0:10, w-10:w].reshape(-1, 3),
        arr[h-10:h, 0:10].reshape(-1, 3),
        arr[h-10:h, w-10:w].reshape(-1, 3),
    ], axis=0)
    if corners.std() > 22.0 or corners.mean() < 190.0:
        return None
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    tol = (10, 10, 10)
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    for sx, sy in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3), (w // 2, 2)]:
        if ff_mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(bgr.copy(), ff_mask, (sx, sy), 255, tol, tol, flags)
    fg = (~(ff_mask[1:-1, 1:-1] > 0)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    ratio = float((fg > 128).mean())
    if ratio < 0.08 or ratio > 0.92:
        return None
    return fg


def extract_clean_mask(im: Image.Image, sess_is, sess_u2, allow_studio: bool = False) -> np.ndarray:
    """Full-coordinate outer silhouette mask combining IS-Net edge sharpness + U2NetP interior rescue."""
    w, h = im.size
    if allow_studio:
        sm = fast_studio_mask(im)
        if sm is not None:
            cnts, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            clean = np.zeros_like(sm)
            if cnts:
                max_area = max(cv2.contourArea(c) for c in cnts)
                for c in cnts:
                    if cv2.contourArea(c) >= max_area * 0.10:
                        cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
            return clean

    small = im.copy()
    small.thumbnail((420, 420), Image.Resampling.LANCZOS)
    a_is = np.array(remove(small, session=sess_is).convert("RGBA"))[:, :, 3]
    a_u2 = np.array(remove(small, session=sess_u2).convert("RGBA"))[:, :, 3]
    fg = ((a_is > 60) | (a_u2 > 95)).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(fg)
    if cnts:
        max_area = max(cv2.contourArea(c) for c in cnts)
        for c in cnts:
            if cv2.contourArea(c) >= max_area * 0.12:
                cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
    mask_full = cv2.resize(clean, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_full = (mask_full > 127).astype(np.uint8) * 255
    if (mask_full > 127).mean() < 0.04:
        mask_full[:, :] = 255
    return mask_full


def render_contour_variants(im: Image.Image, mask: np.ndarray, variants: list[str]) -> dict[str, Image.Image]:
    rgb = np.array(im.convert("RGB"))
    h, w = rgb.shape[:2]
    r_dil = max(2, int(round(max(w, h) * 0.005)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    mask_dil = cv2.dilate(mask, k_dil, iterations=1)
    cnts, _ = cv2.findContours(mask_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    line_w = max(3, int(round(max(w, h) * 0.006)))

    out = {}
    if "contour_line" in variants:
        v = rgb.copy()
        cv2.drawContours(v, cnts, -1, (235, 35, 55), thickness=line_w, lineType=cv2.LINE_AA)
        out["contour_line"] = Image.fromarray(v)

    if "bbox_overlay" in variants:
        v = rgb.copy()
        ys, xs = np.where(mask > 127)
        if len(xs) > 0:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            px, py = int((x1 - x0) * 0.04), int((y1 - y0) * 0.04)
            cv2.rectangle(
                v, (max(0, x0 - px), max(0, y0 - py)),
                (min(w - 1, x1 + px), min(h - 1, y1 + py)),
                (235, 35, 55), thickness=line_w, lineType=cv2.LINE_AA,
            )
        out["bbox_overlay"] = Image.fromarray(v)

    if "contour_dim_bg" in variants or "dim_bg_noline" in variants:
        bg_blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=max(2.5, max(w, h) * 0.006))
        bg_gray = cv2.cvtColor(bg_blur, cv2.COLOR_RGB2GRAY)[:, :, None]
        bg_desat = 0.55 * bg_blur.astype(np.float32) + 0.45 * bg_gray.astype(np.float32)
        bg_dim = np.clip(bg_desat * 0.52, 0, 255)
        soft_a = cv2.GaussianBlur(mask_dil.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
        v_dim = np.clip(rgb.astype(np.float32) * soft_a + bg_dim * (1.0 - soft_a), 0, 255).astype(np.uint8)
        if "dim_bg_noline" in variants:
            out["dim_bg_noline"] = Image.fromarray(v_dim)
        if "contour_dim_bg" in variants:
            v_cd = v_dim.copy()
            cv2.drawContours(v_cd, cnts, -1, (245, 65, 75), thickness=max(2, line_w - 1), lineType=cv2.LINE_AA)
            out["contour_dim_bg"] = Image.fromarray(v_cd)

    if "optical_halo" in variants:
        outer = cv2.GaussianBlur(mask_dil.astype(np.float32) / 255.0, (0, 0), sigmaX=max(5.0, max(w, h) * 0.015))
        halo_only = np.clip(outer - (mask_dil.astype(np.float32) / 255.0), 0.0, 1.0)[:, :, None]
        v_hf = rgb.astype(np.float32) * (1.0 - 0.55 * halo_only)
        fg_blur = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigmaX=1.6)
        fg_sharp = np.clip(rgb.astype(np.float32) + 0.55 * (rgb.astype(np.float32) - fg_blur), 0, 255)
        fg_a = (mask.astype(np.float32) / 255.0)[:, :, None]
        v_h = np.clip(fg_sharp * fg_a + v_hf * (1.0 - fg_a), 0, 255).astype(np.uint8)
        out["optical_halo"] = Image.fromarray(v_h)

    return out


def prepare_all_images(cat_ids: list[str], unk_ids: list[str]):
    """Generate and cache masks + contour-emphasized image variants for eval, unknown, and catalog_v1."""
    print("=== [1/4] Generating full-coordinate masks & 5 Contour+BG variants ===", flush=True)
    sess_is = None
    sess_u2 = None

    def ensure_sessions():
        nonlocal sess_is, sess_u2
        if sess_is is None:
            sess_is = new_session("isnet-general-use")
            sess_u2 = new_session("u2netp")

    splits = [
        ("eval", DATA_DIR / "eval_final", cat_ids, VARIANTS, False),
        ("unknown", DATA_DIR / "unknown_final", unk_ids, VARIANTS, False),
        ("catalog_v1", DATA_DIR / "catalog_v1", cat_ids, ["contour_line", "contour_dim_bg", "dim_bg_noline", "optical_halo"], True),
    ]
    for split_name, src_dir, id_list, var_list, allow_studio in splits:
        mask_dir = CONTOUR_DIR / f"masks_{split_name}"
        mask_dir.mkdir(parents=True, exist_ok=True)
        for v in var_list:
            (CONTOUR_DIR / f"{split_name}_{v}").mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        generated = 0
        for idx, kid in enumerate(id_list):
            m_path = mask_dir / f"{kid}.png"
            all_exist = m_path.exists() and all((CONTOUR_DIR / f"{split_name}_{v}" / f"{kid}.jpg").exists() for v in var_list)
            if all_exist:
                continue
            im = Image.open(src_dir / f"{kid}.jpg").convert("RGB")
            if m_path.exists():
                mask = np.array(Image.open(m_path).convert("L"))
            else:
                if not allow_studio:
                    ensure_sessions()
                else:
                    # Only load sessions if fast_studio_mask returns None
                    sm = fast_studio_mask(im)
                    if sm is None:
                        ensure_sessions()
                mask = extract_clean_mask(im, sess_is, sess_u2, allow_studio=allow_studio)
                Image.fromarray(mask, mode="L").save(m_path)
            rendered = render_contour_variants(im, mask, var_list)
            for v, vim in rendered.items():
                vim.save(CONTOUR_DIR / f"{split_name}_{v}" / f"{kid}.jpg", "JPEG", quality=92)
            generated += 1
            if (idx + 1) % 25 == 0 or idx + 1 == len(id_list):
                print(f"  [{split_name}] {idx+1}/{len(id_list)} (newly generated={generated}, {time.time()-t0:.1f}s)", flush=True)

    # Save 4 visual demo thumbnails into docs/assets/contour_demo/
    demo_dir = ROOT / "docs" / "assets" / "contour_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for kid in ["K003", "K009", "K025", "K033"]:
        for v in ["contour_line", "bbox_overlay", "contour_dim_bg", "dim_bg_noline", "optical_halo"]:
            im = Image.open(CONTOUR_DIR / f"eval_{v}" / f"{kid}.jpg").convert("RGB")
            im.thumbnail((320, 320), Image.Resampling.LANCZOS)
            im.save(demo_dir / f"{kid}_{v}.jpg", "JPEG", quality=84)
    print("  Saved demo thumbnails in docs/assets/contour_demo/", flush=True)


def load_img_list(folder: Path, ids: list[str]) -> list[Image.Image]:
    return [Image.open(folder / f"{kid}.jpg").convert("RGB") for kid in ids]


@torch.no_grad()
def extract_clip(hf_id: str, sets: dict[str, list[Image.Image]], prefix: str):
    missing = {k: v for k, v in sets.items() if not (CONTOUR_CACHE / f"{prefix}_{k}.npy").exists()}
    if not missing:
        return
    proc = CLIPProcessor.from_pretrained(hf_id)
    model = CLIPModel.from_pretrained(hf_id)
    model.eval()
    for k, imgs in missing.items():
        t0 = time.time()
        embs = []
        for i in range(0, len(imgs), 16):
            inputs = proc(images=imgs[i:i+16], return_tensors="pt")
            out = model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            embs.append(F.normalize(out.float(), dim=-1).cpu().numpy())
        arr = np.concatenate(embs, axis=0)
        np.save(CONTOUR_CACHE / f"{prefix}_{k}.npy", arr)
        print(f"  [{prefix}] {k}: {arr.shape} ({(time.time()-t0)/len(imgs)*1000:.1f} ms/img)", flush=True)
    del model, proc
    gc.collect()


@torch.no_grad()
def extract_dinov2(hf_id: str, sets: dict[str, list[Image.Image]], prefix: str, batch_size: int = 16):
    missing = {k: v for k, v in sets.items() if not (CONTOUR_CACHE / f"{prefix}_{k}.npy").exists()}
    if not missing:
        return
    proc = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)
    model.eval()
    for k, imgs in missing.items():
        t0 = time.time()
        embs = []
        for i in range(0, len(imgs), batch_size):
            inputs = proc(images=imgs[i:i+batch_size], return_tensors="pt")
            out = model(**inputs)
            cls_tok = out.last_hidden_state[:, 0].float()
            patch_mean = out.last_hidden_state[:, 1:].float().mean(dim=1)
            feat = F.normalize(F.normalize(cls_tok, dim=-1) + F.normalize(patch_mean, dim=-1), dim=-1)
            embs.append(feat.cpu().numpy())
        arr = np.concatenate(embs, axis=0)
        np.save(CONTOUR_CACHE / f"{prefix}_{k}.npy", arr)
        print(f"  [{prefix}] {k}: {arr.shape} ({(time.time()-t0)/len(imgs)*1000:.1f} ms/img)", flush=True)
    del model, proc
    gc.collect()


@torch.no_grad()
def extract_siglip(hf_id: str, sets: dict[str, list[Image.Image]], prefix: str, batch_size: int = 8):
    missing = {k: v for k, v in sets.items() if not (CONTOUR_CACHE / f"{prefix}_{k}.npy").exists()}
    if not missing:
        return
    proc = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)
    model.eval()
    vision = model.vision_model if hasattr(model, "vision_model") else model
    for k, imgs in missing.items():
        t0 = time.time()
        embs = []
        for i in range(0, len(imgs), batch_size):
            inputs = proc(images=imgs[i:i+batch_size], return_tensors="pt")
            out = vision(pixel_values=inputs["pixel_values"])
            feat = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out.last_hidden_state.mean(dim=1)
            embs.append(F.normalize(feat.float(), dim=-1).cpu().numpy())
        arr = np.concatenate(embs, axis=0)
        np.save(CONTOUR_CACHE / f"{prefix}_{k}.npy", arr)
        print(f"  [{prefix}] {k}: {arr.shape} ({(time.time()-t0)/len(imgs)*1000:.1f} ms/img)", flush=True)
    del model, vision, proc
    gc.collect()


def eval_sim(sim: np.ndarray, cat_meta: list[dict]) -> dict:
    n = len(cat_meta)
    t1, t3, t5, mrr = 0, 0, 0, 0.0
    hard_h, hard_t, same_ms = 0, 0, 0
    tiers = {}
    for qi, m in enumerate(cat_meta):
        order = np.argsort(-sim[qi])
        rank = int(np.where(order == qi)[0][0]) + 1
        h1, h3, h5 = rank == 1, rank <= 3, rank <= 5
        t1 += int(h1)
        t3 += int(h3)
        t5 += int(h5)
        mrr += 1.0 / rank
        ts = tiers.setdefault(m["eval_tier"], {"n": 0, "h1": 0})
        ts["n"] += 1
        ts["h1"] += int(h1)
        if m["is_hard_group"]:
            hard_t += 1
            hard_h += int(h1)
            if not h1 and cat_meta[int(order[0])]["group"] == m["group"]:
                same_ms += 1
    return {
        "top1": round(t1 / n * 100, 1),
        "top3": round(t3 / n * 100, 1),
        "top5": round(t5 / n * 100, 1),
        "mrr": round(mrr / n, 4),
        "hard_group_top1": round(hard_h / max(1, hard_t) * 100, 1),
        "same_ms_wrong_grade": same_ms,
        "tiers": {k: round(v["h1"] / v["n"] * 100, 1) for k, v in sorted(tiers.items())},
    }


def main():
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text())
    cat_meta, unk_meta = meta["catalog"], meta["unknown"]
    cat_ids = [m["id"] for m in cat_meta]
    unk_ids = [u["id"] for u in unk_meta]

    prepare_all_images(cat_ids, unk_ids)

    print(f"\n=== [2/4] Extracting embeddings (stage={stage}) ===", flush=True)
    eval_sets = {v: load_img_list(CONTOUR_DIR / f"eval_{v}", cat_ids) for v in VARIANTS}
    unk_sets = {f"u_{v}": load_img_list(CONTOUR_DIR / f"unknown_{v}", unk_ids) for v in VARIANTS}
    cat_sets = {
        f"c1_{v}": load_img_list(CONTOUR_DIR / f"catalog_v1_{v}", cat_ids)
        for v in ["contour_line", "contour_dim_bg", "dim_bg_noline", "optical_halo"]
    }
    eval_flip_sets = {
        f"{v}_flip": [im.transpose(Image.FLIP_LEFT_RIGHT) for im in eval_sets[v]]
        for v in ["contour_line", "contour_dim_bg", "dim_bg_noline", "optical_halo"]
    }

    if stage in ("all", "s1_fast"):
        extract_clip("openai/clip-vit-base-patch16", eval_sets, "clip16")
        extract_dinov2("facebook/dinov2-small", eval_sets, "dinov2s", batch_size=16)
        extract_dinov2("facebook/dinov2-base", eval_sets, "dinov2b", batch_size=12)
        if stage == "s1_fast":
            print("Stage s1_fast complete!", flush=True)
            return
    if stage in ("all", "b1"):
        extract_siglip("google/siglip2-base-patch16-384", {**eval_sets, **unk_sets, "c1_contour_line": cat_sets["c1_contour_line"]}, "siglip2", batch_size=8)
        if stage == "b1":
            print("Stage b1 complete!", flush=True)
            return
    if stage in ("all", "b2"):
        extract_siglip("google/siglip2-base-patch16-384", cat_sets, "siglip2", batch_size=8)
        if stage == "b2":
            print("Stage b2 complete!", flush=True)
            return
    if stage in ("all", "b3"):
        extract_siglip("google/siglip-base-patch16-384", {k: eval_sets[k] for k in ["contour_line", "bbox_overlay", "contour_dim_bg"]}, "siglip1", batch_size=8)
        if stage == "b3":
            print("Stage b3 complete!", flush=True)
            return
    if stage in ("all", "b4"):
        extract_siglip("google/siglip-base-patch16-384", {**eval_sets, **unk_sets}, "siglip1", batch_size=8)
        if stage == "b4":
            print("Stage b4 complete!", flush=True)
            return

    print("\n=== [3/4] Evaluating 5 Models x 8 Preprocessing Matrix + Both-Side + Step 7 Integration ===", flush=True)
    cb16 = np.load(CACHE_DIR / "clip16.npz")
    ds = np.load(CACHE_DIR / "dinov2s_embs.npz")
    crop_others = np.load(CACHE_DIR / "crop_others.npz")
    sig1 = {p.stem: np.load(p) for p in (CACHE_DIR / "siglip_parts").glob("*.npy")}
    sig2 = {p.stem: np.load(p) for p in (CACHE_DIR / "siglip2_parts").glob("*.npy")}
    db = {p.stem: np.load(p) for p in (CACHE_DIR / "dinov2b_parts").glob("*.npy") if not p.stem.endswith("_p")}
    dbp = {p.stem[:-2]: np.load(p) for p in (CACHE_DIR / "dinov2b_parts").glob("*_p.npy")}

    def ld(prefix, key):
        return np.load(CONTOUR_CACHE / f"{prefix}_{key}.npy")

    # 1. Full 5-Model x 8-Method Matrix (1-View Raw Catalog vs Preprocessed Query)
    model_specs = [
        ("SigLIP 2 Base-384", "siglip2", sig2["c1_raw"], sig2["q_raw"], sig2["c1_nb"], sig2["q_nb"], sig2["q_crop"]),
        ("SigLIP Base-384",   "siglip1", sig1["c1_raw"], sig1["q_raw"], sig1["c1_nb"], sig1["q_nb"], sig1["q_crop"]),
        ("CLIP ViT-B/16",     "clip16",  cb16["c"],      cb16["q"],     cb16["cn"],    cb16["qn"],   crop_others["clip16_q_crop"]),
        ("DINOv2 ViT-S/14",   "dinov2s", ds["c1_raw"],   ds["q_raw"],   ds["c1_nb"],   ds["q_nb"],   crop_others["dinov2s_q_crop"]),
        ("DINOv2 ViT-B/14",   "dinov2b", db["c1_raw"],   db["q_raw"],   db["c1_nb"],   db["q_nb"],   crop_others["dinov2b_q_crop"]),
    ]

    matrix_rows = []
    for name, pfx, c_raw, q_raw, c_nb, q_nb, q_crop in model_specs:
        r_raw = eval_sim(q_raw @ c_raw.T, cat_meta)
        r_nb = eval_sim(q_nb @ c_nb.T, cat_meta)
        r_cr = eval_sim(q_crop @ c_raw.T, cat_meta)
        row = {
            "model": name,
            "key": pfx,
            "raw": r_raw,
            "nobg": r_nb,
            "crop": r_cr,
        }
        for v in VARIANTS:
            row[v] = eval_sim(ld(pfx, v) @ c_raw.T, cat_meta)
        matrix_rows.append(row)

    print("\n--- 5 Models x 8 Preprocessing Methods (Top-1 % / T3_wild / T4_hard) ---")
    hdr = f"{'Model':20s} | {'Raw':>6s} | {'rembg':>6s} | {'BBoxCr':>6s} | {'RedCnt':>6s} | {'RedBox':>6s} | {'CntDim':>6s} | {'DimNoL':>6s} | {'OptHal':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in matrix_rows:
        print(
            f"{r['model']:20s} | {r['raw']['top1']:5.1f}% | {r['nobg']['top1']:5.1f}% | {r['crop']['top1']:5.1f}% | "
            f"{r['contour_line']['top1']:5.1f}% | {r['bbox_overlay']['top1']:5.1f}% | {r['contour_dim_bg']['top1']:5.1f}% | "
            f"{r['dim_bg_noline']['top1']:5.1f}% | {r['optical_halo']['top1']:5.1f}%"
        )

    print("\n--- SigLIP 2 Base-384 Tier-by-Tier Breakdown (T1 / T2 / T3_wild / T4_hard / Hard57) ---")
    s2r = matrix_rows[0]
    for m_key, m_lbl in [
        ("raw", "Raw (生画像・背景あり)"),
        ("nobg", "Pixel Cutout (rembg切り抜き)"),
        ("crop", "BBox Crop (背景切除クロップ)"),
        ("contour_line", "赤輪郭線 + 背景そのまま"),
        ("bbox_overlay", "赤枠BBox + 背景そのまま"),
        ("contour_dim_bg", "赤輪郭線 + 背景減光ボカシ"),
        ("dim_bg_noline", "輪郭分離・背景減光(線なし)"),
        ("optical_halo", "自然光学ハロー + 背景そのまま"),
    ]:
        d = s2r[m_key]
        t = d["tiers"]
        print(f"  {m_lbl:28s} | Top1={d['top1']:5.1f}% | Top3={d['top3']:5.1f}% | T1={t['T1_pose']:5.1f} T2={t['T2_closeup']:5.1f} T3={t['T3_wild_bg']:5.1f} T4={t['T4_hard_deg']:5.1f} | Hard57={d['hard_group_top1']:5.1f}%")

    # 2. Both-side Contour Test on SigLIP 2 (Query-only vs Both-side Catalog+Query)
    both_side = {}
    for v in ["contour_line", "contour_dim_bg", "dim_bg_noline", "optical_halo"]:
        q_v = ld("siglip2", v)
        c_v = ld("siglip2", f"c1_{v}")
        both_side[v] = {
            "query_only": eval_sim(q_v @ sig2["c1_raw"].T, cat_meta),
            "both_sides": eval_sim(q_v @ c_v.T, cat_meta),
        }
    print("\n--- SigLIP 2: Query-Only Contour vs Both-Side (Catalog+Query) Contour ---")
    for v, res in both_side.items():
        qo, bs = res["query_only"], res["both_sides"]
        print(f"  {v:16s} | Query-only={qo['top1']:5.1f}% (T3={qo['tiers']['T3_wild_bg']:4.0f} T4={qo['tiers']['T4_hard_deg']:4.0f}) | Both-sides={bs['top1']:5.1f}% (T3={bs['tiers']['T3_wild_bg']:4.0f} T4={bs['tiers']['T4_hard_deg']:4.0f}) | Δ={bs['top1']-qo['top1']:+.1f}pt")

    # 3. Step 7 Pipeline Integration Tests (Replacement & Fusion + Open-Set AUROC)
    def fg_masks(folder, id_list):
        ms = []
        for kid in id_list:
            m = np.array(Image.open(folder / f"{kid}_mask.png").convert("L").resize((16, 16), Image.BILINEAR))
            fg = (m > 30).reshape(-1)
            if fg.sum() < 12:
                fg = np.ones(256, dtype=bool)
            ms.append(fg)
        return np.stack(ms)

    def fg_lab(folder, id_list):
        hs = []
        for kid in id_list:
            im = Image.open(folder / f"{kid}.jpg").convert("RGB").resize((224, 224))
            msk = (np.array(Image.open(folder / f"{kid}_mask.png").convert("L").resize((224, 224))) > 60).astype(np.uint8) * 255
            lab = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2LAB)
            hab = cv2.calcHist([lab], [1, 2], msk, [16, 16], [0, 256, 0, 256]).flatten()
            hab /= hab.sum() + 1e-6
            hl = cv2.calcHist([lab], [0], msk, [12], [0, 256]).flatten()
            hl = hl / (hl.sum() + 1e-6) * 0.35
            hs.append(np.concatenate([hab, hl]).astype(np.float32))
        return l2_norm(np.sqrt(np.maximum(np.stack(hs), 0.0)))

    mq, mu = fg_masks(DATA_DIR / "nobg_eval", cat_ids), fg_masks(DATA_DIR / "nobg_unknown", unk_ids)
    m1, m2, m3 = fg_masks(DATA_DIR / "nobg_v1", cat_ids), fg_masks(DATA_DIR / "nobg_v2", cat_ids), fg_masks(DATA_DIR / "nobg_v3", cat_ids)
    lq, lu = fg_lab(DATA_DIR / "nobg_eval", cat_ids), fg_lab(DATA_DIR / "nobg_unknown", unk_ids)
    l1, l2, l3 = fg_lab(DATA_DIR / "nobg_v1", cat_ids), fg_lab(DATA_DIR / "nobg_v2", cat_ids), fg_lab(DATA_DIR / "nobg_v3", cat_ids)
    cps, cms, cls = [dbp["c1_nb"], dbp["c2_nb"], dbp["c3_nb"]], [m1, m2, m3], [l1, l2, l3]

    def rerank(base, qp_arr, qm_arr, ql_arr):
        out = base.copy()
        for qi in range(base.shape[0]):
            idx = np.argsort(-base[qi])[:12]
            qpi = qp_arr[qi][qm_arr[qi]].astype(np.float32)
            ps, cs = np.zeros(12), np.zeros(12)
            for j, ci in enumerate(idx):
                bp, bc = -1e9, -1e9
                for vi in range(3):
                    cpi = cps[vi][ci][cms[vi][ci]].astype(np.float32)
                    pm = qpi @ cpi.T
                    p = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if p > bp:
                        bp = p
                    c = float(np.dot(ql_arr[qi], cls[vi][ci]))
                    if c > bc:
                        bc = c
                ps[j], cs[j] = bp, bc
            bc0 = base[qi, idx]
            bs = max(float(bc0.std()), 0.03)
            pz = (ps - ps.mean()) / max(float(ps.std()), 1e-4)
            cz = (cs - cs.mean()) / max(float(cs.std()), 1e-4)
            comb = bc0 + 0.32 * bs * pz + 0.14 * bs * cz
            tail = float(np.sort(base[qi])[-13])
            out[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
        return out

    c2_m = l2_norm((sig2["c1_raw"] + sig2["c2_raw"] + sig2["c3_raw"]) / 3.0)
    c1_m = l2_norm((sig1["c1_raw"] + sig1["c2_raw"] + sig1["c3_raw"]) / 3.0)

    # Baseline Step 7
    q2_s7 = l2_norm(0.35 * sig2["q_raw"] + 0.35 * sig2["q_crop"] + 0.20 * sig2["q_crop_f"] + 0.10 * sig2["q_crop_u"])
    q1_s7 = l2_norm(0.65 * sig1["q_crop"] + 0.35 * sig1["q_crop_f"])
    sim_s7_base = 0.55 * (q2_s7 @ c2_m.T) + 0.45 * (q1_s7 @ c1_m.T)
    sim_s7_rr = rerank(sim_s7_base, dbp["q_nb"], mq, lq)
    u2_s7 = l2_norm(0.35 * sig2["u_raw"] + 0.35 * sig2["u_crop"] + 0.20 * sig2["u_crop_f"] + 0.10 * sig2["u_crop_u"])
    u1_s7 = l2_norm(0.65 * sig1["u_crop"] + 0.35 * sig1["u_crop_f"])
    sim_u_s7_rr = rerank(0.55 * (u2_s7 @ c2_m.T) + 0.45 * (u1_s7 @ c1_m.T), dbp["u_nb"], mu, lu)

    def calc_auc(sk, su):
        def sig(S):
            ss = np.sort(S, axis=1)
            return 0.65 * ss[:, -1] + 0.35 * ((ss[:, -1] - ss[:, -2]) * 3.5)
        y = np.concatenate([np.ones(len(sk)), np.zeros(len(su))])
        return round(float(roc_auc_score(y, np.concatenate([sig(sk), sig(su)]))), 4)

    step7_tests = {
        "step7_baseline_bbox_crop": {
            "label": "Step 7 現行（BBoxクロップ＋Raw＋3面＋リランク）",
            **eval_sim(sim_s7_rr, cat_meta),
            "open_set_auroc": calc_auc(sim_s7_rr, sim_u_s7_rr),
        }
    }

    for v, v_lbl in [
        ("contour_line", "赤輪郭線＋背景"),
        ("contour_dim_bg", "赤輪郭線＋背景減光ボカシ"),
        ("dim_bg_noline", "輪郭分離・背景減光(線なし)"),
        ("optical_halo", "自然光学ハロー＋背景"),
    ]:
        # A) Replace BBox crop with Contour+BG (no cropping at all, full background kept!)
        q2_rep = l2_norm(0.35 * sig2["q_raw"] + 0.65 * ld("siglip2", v))
        q1_rep = l2_norm(0.35 * sig1["q_raw"] + 0.65 * ld("siglip1", v))
        sim_rep_rr = rerank(0.55 * (q2_rep @ c2_m.T) + 0.45 * (q1_rep @ c1_m.T), dbp["q_nb"], mq, lq)

        u2_rep = l2_norm(0.35 * sig2["u_raw"] + 0.65 * ld("siglip2", f"u_{v}"))
        u1_rep = l2_norm(0.35 * sig1["u_raw"] + 0.65 * ld("siglip1", f"u_{v}"))
        sim_u_rep_rr = rerank(0.55 * (u2_rep @ c2_m.T) + 0.45 * (u1_rep @ c1_m.T), dbp["u_nb"], mu, lu)

        step7_tests[f"step7_replace_{v}"] = {
            "label": f"Step 7 置換（クロップなし・{v_lbl}）",
            **eval_sim(sim_rep_rr, cat_meta),
            "open_set_auroc": calc_auc(sim_rep_rr, sim_u_rep_rr),
        }

        # B) Fuse Contour+BG WITH existing Step 7 BBox Crop TTA
        q2_fus = l2_norm(0.25 * sig2["q_raw"] + 0.30 * sig2["q_crop"] + 0.15 * sig2["q_crop_f"] + 0.10 * sig2["q_crop_u"] + 0.20 * ld("siglip2", v))
        q1_fus = l2_norm(0.50 * sig1["q_crop"] + 0.25 * sig1["q_crop_f"] + 0.25 * ld("siglip1", v))
        sim_fus_rr = rerank(0.55 * (q2_fus @ c2_m.T) + 0.45 * (q1_fus @ c1_m.T), dbp["q_nb"], mq, lq)

        u2_fus = l2_norm(0.25 * sig2["u_raw"] + 0.30 * sig2["u_crop"] + 0.15 * sig2["u_crop_f"] + 0.10 * sig2["u_crop_u"] + 0.20 * ld("siglip2", f"u_{v}"))
        u1_fus = l2_norm(0.50 * sig1["u_crop"] + 0.25 * sig1["u_crop_f"] + 0.25 * ld("siglip1", f"u_{v}"))
        sim_u_fus_rr = rerank(0.55 * (u2_fus @ c2_m.T) + 0.45 * (u1_fus @ c1_m.T), dbp["u_nb"], mu, lu)

        step7_tests[f"step7_fuse_{v}"] = {
            "label": f"Step 7 融合（BBoxクロップ ＋ {v_lbl}）",
            **eval_sim(sim_fus_rr, cat_meta),
            "open_set_auroc": calc_auc(sim_fus_rr, sim_u_fus_rr),
        }

    print("\n--- Step 7 Pipeline Integration (Replace Crop vs Fuse with Crop) ---")
    for k, d in step7_tests.items():
        t = d["tiers"]
        print(f"  {d['label']:46s} | Top1={d['top1']:5.1f}% | Top3={d['top3']:5.1f}% | Top5={d['top5']:5.1f}% | T1={t['T1_pose']:4.0f} T2={t['T2_closeup']:4.0f} T3={t['T3_wild_bg']:4.0f} T4={t['T4_hard_deg']:4.0f} | Hard57={d['hard_group_top1']:5.1f}% | AUC={d['open_set_auroc']:.3f}")

    out_obj = {
        "matrix_5x8": matrix_rows,
        "both_side_siglip2": both_side,
        "step7_integration": step7_tests,
    }
    (DATA_DIR / "contour_bg_results.json").write_text(json.dumps(out_obj, ensure_ascii=False, indent=2))
    print("\n=== [4/4] Saved data/contour_bg_results.json ===", flush=True)


if __name__ == "__main__":
    main()
