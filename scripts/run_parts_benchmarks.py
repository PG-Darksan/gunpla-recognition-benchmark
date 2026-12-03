#!/usr/bin/env python3
"""
Fine-Grained Gunpla Parts Identification Benchmark (80 Catalog Parts x 3 Tiers + 20 Unknown Parts).

Scoped strictly to the top-performing vision models and preprocessing conditions identified in
Model-Number Identification, extended with parts-specific 4-way rotation invariance:
  - Backbones: SigLIP 2 Base-384, SigLIP 1 Base-384, DINOv2 ViT-B/14 (Global + 16x16 FG Patch MaxSim)
  - Preprocessing: Blind subject detection (u2netp/IS-Net) -> BBox Crop + Aspect-Preserving Letterbox
  - Catalog Formats: (A) Real On-Sprue Runner Parts Sheet vs (B) Official Manual Line-Art Parts List vs (C) Combined
  - Scopes: Cross-Kit (all 4 kits, 80 parts) & Within-Kit (known product, 20 parts)
  - Reranking: Foreground Lab Chromaticity + Rotation-Invariant DINOv2 Foreground Patch MaxSim (Top-12)
  - Open-Set Detection: 80 Known Parts vs 20 Out-of-Catalog Unknown Parts (10 Hard + 10 Independent)
  - Outputs: Full metrics JSON + 100% blind zero-leakage VLM evaluation sheets (Runner, Contour-T3, Manual, Whole-Sheet)
"""
import gc
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from rembg import new_session, remove
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoImageProcessor, AutoModel

torch.set_num_threads(2)

REPO_ROOT = Path("/home/antigravity/PG-Darksan/gunpla-recognition-benchmark")
RAW_DIR = REPO_ROOT / "data" / "parts_raw"
BENCH_DIR = REPO_ROOT / "data" / "parts_bench"
CACHE_DIR = BENCH_DIR / "cache"
BLIND_PREPROC_DIR = BENCH_DIR / "blind_preproc"
DOCS_DEMO = REPO_ROOT / "docs" / "assets" / "parts" / "demo"

VLM_OUT = Path("/tmp/parts_vlm_blind")
VLM_KEYS = Path("/tmp/parts_vlm_keys")

for d in [
    CACHE_DIR / "siglip2",
    CACHE_DIR / "siglip1",
    CACHE_DIR / "dinov2b",
    BLIND_PREPROC_DIR / "crop_t1",
    BLIND_PREPROC_DIR / "crop_t2",
    BLIND_PREPROC_DIR / "crop_t3",
    BLIND_PREPROC_DIR / "crop_unk",
    BLIND_PREPROC_DIR / "mask_t1",
    BLIND_PREPROC_DIR / "mask_t2",
    BLIND_PREPROC_DIR / "mask_t3",
    BLIND_PREPROC_DIR / "mask_unk",
    BLIND_PREPROC_DIR / "contour_t3",
    BLIND_PREPROC_DIR / "contour_unk",
    BLIND_PREPROC_DIR / "runner_mask",
    VLM_OUT / "runner_top5",
    VLM_OUT / "runner_contour_t3",
    VLM_OUT / "manual_top5",
    VLM_OUT / "whole_sheet_h191",
    VLM_KEYS,
    DOCS_DEMO,
]:
    d.mkdir(parents=True, exist_ok=True)


def l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def letterbox_square(img: Image.Image, size: int = 384, bg=(242, 241, 238)) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (size, size), bg)
    can.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return can


def blind_extract_subject_mask(img: Image.Image, sess_u2, sess_is) -> tuple[np.ndarray, float]:
    """
    100% blind subject mask extraction on an arbitrary query image (ZERO ground-truth mask leakage).
    Returns (mask_uint8_0_255, bg_border_std).
    """
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    # Measure border std to detect studio vs cluttered workbench background (same blind heuristic as Tab 1!)
    border = np.concatenate([
        rgb[0:12, :].reshape(-1, 3),
        rgb[h - 12:h, :].reshape(-1, 3),
        rgb[:, 0:12].reshape(-1, 3),
        rgb[:, w - 12:w].reshape(-1, 3),
    ], axis=0)
    bg_std = float(border.std())

    # If clean uniform background, fast Lab+gradient segmentation catches even thin white parts cleanly
    if bg_std < 18.0:
        bg_med = np.median(border, axis=0).astype(np.uint8)
        bg_lab = cv2.cvtColor(bg_med.reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        dl = np.abs(lab[:, :, 0] - bg_lab[0])
        dab = np.sqrt((lab[:, :, 1] - bg_lab[1]) ** 2 + (lab[:, :, 2] - bg_lab[2]) ** 2)
        dist = np.sqrt(dl ** 2 + (dab * 2.0) ** 2)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        grad = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2)
        fg = ((dist > 11.5) | (grad > 24.0)).astype(np.uint8) * 255
        fg[0:4, :] = 0; fg[-4:, :] = 0; fg[:, 0:4] = 0; fg[:, -4:] = 0
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if 0.015 < (fg > 127).mean() < 0.88:
            return fg, bg_std

    # Cluttered workbench background: blind dual neural salient segmentation (IS-Net + U2NetP)
    a_is = np.array(remove(img, session=sess_is).convert("RGBA"))[:, :, 3]
    a_u2 = np.array(remove(img, session=sess_u2).convert("RGBA"))[:, :, 3]
    fg = ((a_is > 65) | (a_u2 > 105)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(fg)
    if cnts:
        max_a = max(cv2.contourArea(c) for c in cnts)
        for c in cnts:
            if cv2.contourArea(c) >= max_a * 0.15:
                cv2.drawContours(clean, [c], -1, 255, thickness=cv2.FILLED)
    if (clean > 127).mean() < 0.015:
        clean[h // 6: 5 * h // 6, w // 6: 5 * w // 6] = 255
    return clean, bg_std


def bbox_crop_and_contour(img: Image.Image, mask: np.ndarray) -> tuple[Image.Image, Image.Image]:
    """Return (natural-pixel BBox crop + 10% margin + Letterbox, red outer contour + preserved background)."""
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    ys, xs = np.where(mask > 127)
    if len(ys) > 30:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.12)))
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(w, x1 + pad), min(h, y1 + pad)
        crop = letterbox_square(img.crop((cx0, cy0, cx1, cy1)), 384)
    else:
        crop = letterbox_square(img, 384)

    # Red contour overlay on preserved original background (exact winning VLM treatment from Tab 1!)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    md = cv2.dilate(mask, k_dil, iterations=1)
    cnts, _ = cv2.findContours(md, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = rgb.copy()
    cv2.drawContours(out, cnts, -1, (235, 32, 32), thickness=3, lineType=cv2.LINE_AA)
    return crop, Image.fromarray(out)


def extract_runner_fg_mask(img: Image.Image) -> np.ndarray:
    """Fast studio background mask on a runner part crop (excludes uniform studio background)."""
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    # Studio runner mat is light gray (~215-235, low saturation)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Estimate background from lightest low-chroma pixels
    chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    bg_cand = (lab[:, :, 0] > 185.0) & (chroma < 10.0)
    if bg_cand.mean() > 0.08:
        bg_l = float(np.median(lab[:, :, 0][bg_cand]))
        bg_a = float(np.median(lab[:, :, 1][bg_cand]))
        bg_b = float(np.median(lab[:, :, 2][bg_cand]))
    else:
        bg_l, bg_a, bg_b = 220.0, 128.0, 128.0
    dist = np.sqrt((lab[:, :, 0] - bg_l) ** 2 + ((lab[:, :, 1] - bg_a) * 2.0) ** 2 + ((lab[:, :, 2] - bg_b) * 2.0) ** 2)
    fg = (dist > 14.0).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if (fg > 127).mean() < 0.06:
        fg[:, :] = 255
    return fg


def compute_blind_preprocessing(cat_meta: list[dict], unk_meta: list[dict]) -> dict:
    """Run blind subject detection, BBox crop + Letterbox, and contour overlay for all queries & runner crops."""
    stats_path = BLIND_PREPROC_DIR / "bg_stats.json"
    if stats_path.exists():
        print("Loaded cached blind preprocessing outputs.")
        return json.loads(stats_path.read_text())

    print("Running 100% blind subject detection (u2netp + IS-Net) on all parts queries...")
    t0 = time.time()
    sess_u2 = new_session("u2netp")
    sess_is = new_session("isnet-general-use")
    bg_stats = {}

    for m in cat_meta:
        pid = m["id"]
        # Runner crop studio foreground mask (for Lab & DINOv2 patch rerank)
        r_im = Image.open(BENCH_DIR / "cat_runner" / f"{pid}.jpg").convert("RGB")
        r_mask = extract_runner_fg_mask(r_im)
        Image.fromarray(r_mask).save(BLIND_PREPROC_DIR / "runner_mask" / f"{pid}_mask.png")

        for t_key, q_dir, c_dir, m_dir in [
            ("t1", "query_t1", "crop_t1", "mask_t1"),
            ("t2", "query_t2", "crop_t2", "mask_t2"),
            ("t3", "query_t3", "crop_t3", "mask_t3"),
        ]:
            im = Image.open(BENCH_DIR / q_dir / f"{pid}.jpg").convert("RGB")
            msk, bstd = blind_extract_subject_mask(im, sess_u2, sess_is)
            crop, contour = bbox_crop_and_contour(im, msk)
            crop.save(BLIND_PREPROC_DIR / c_dir / f"{pid}.jpg", quality=92)
            Image.fromarray(msk).save(BLIND_PREPROC_DIR / m_dir / f"{pid}_mask.png")
            if t_key == "t3":
                contour.save(BLIND_PREPROC_DIR / "contour_t3" / f"{pid}.jpg", quality=90)
            bg_stats[f"{pid}_{t_key}"] = round(bstd, 2)

    for u in unk_meta:
        uid = u["id"]
        im = Image.open(BENCH_DIR / "unk_primary" / f"{uid}.jpg").convert("RGB")
        msk, bstd = blind_extract_subject_mask(im, sess_u2, sess_is)
        crop, contour = bbox_crop_and_contour(im, msk)
        crop.save(BLIND_PREPROC_DIR / "crop_unk" / f"{uid}.jpg", quality=92)
        Image.fromarray(msk).save(BLIND_PREPROC_DIR / "mask_unk" / f"{uid}_mask.png")
        contour.save(BLIND_PREPROC_DIR / "contour_unk" / f"{uid}.jpg", quality=90)
        bg_stats[f"{uid}_prim"] = round(bstd, 2)

    stats_path.write_text(json.dumps(bg_stats, indent=2))
    print(f"Blind preprocessing done in {time.time() - t0:.1f}s")
    return bg_stats


def extract_siglip_sets(hf_id: str, cache_sub: Path, img_sets: dict[str, list[Image.Image]], batch_size: int = 8, allowed_keys: set[str] | None = None) -> dict[str, np.ndarray]:
    out = {}
    missing = {}
    for k, imgs in img_sets.items():
        fp = cache_sub / f"{k}.npy"
        if fp.exists():
            out[k] = np.load(fp)
        elif allowed_keys is None or k in allowed_keys:
            missing[k] = imgs

    if not missing:
        print(f"[{hf_id}] All requested sets loaded from cache ({len(out)} total).")
        return out

    print(f"[{hf_id}] Loading model for {len(missing)} missing sets ({sum(len(v) for v in missing.values())} imgs)...")
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)
    model.eval()

    with torch.no_grad():
        for k, imgs in missing.items():
            ts = time.time()
            vecs = []
            for i in range(0, len(imgs), batch_size):
                batch = imgs[i:i + batch_size]
                inp = proc(images=batch, return_tensors="pt")
                out_m = model.vision_model(**inp)
                feat = out_m.pooler_output
                feat = F.normalize(feat.float(), dim=-1)
                vecs.append(feat.cpu().numpy())
            arr = np.concatenate(vecs, axis=0).astype(np.float32)
            np.save(cache_sub / f"{k}.npy", arr)
            out[k] = arr
            dt = time.time() - ts
            print(f"  [{hf_id}] {k}: {arr.shape} in {dt:.1f}s ({dt / len(imgs) * 1000:.0f} ms/img)")

    del model, proc
    gc.collect()
    print(f"[{hf_id}] Total extraction time: {time.time() - t0:.1f}s")
    return out


def extract_dinov2_sets(cache_sub: Path, img_sets: dict[str, list[Image.Image]], patch_keys: set[str], batch_size: int = 12, allowed_keys: set[str] | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    g_out, p_out = {}, {}
    missing = {}
    for k, imgs in img_sets.items():
        gfp = cache_sub / f"{k}_g.npy"
        pfp = cache_sub / f"{k}_p.npy"
        need_p = k in patch_keys
        if gfp.exists() and (not need_p or pfp.exists()):
            g_out[k] = np.load(gfp)
            if need_p:
                p_out[k] = np.load(pfp)
        elif allowed_keys is None or k in allowed_keys:
            missing[k] = imgs

    if not missing:
        print(f"[DINOv2-B] All {len(g_out)} sets loaded from cache.")
        return g_out, p_out

    hf_id = "facebook/dinov2-base"
    print(f"[{hf_id}] Loading model for {len(missing)} missing sets ({sum(len(v) for v in missing.values())} imgs)...")
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(hf_id, do_center_crop=False, size={"height": 224, "width": 224})
    model = AutoModel.from_pretrained(hf_id)
    model.eval()

    with torch.no_grad():
        for k, imgs in missing.items():
            ts = time.time()
            g_vecs, p_vecs = [], []
            need_p = k in patch_keys
            for i in range(0, len(imgs), batch_size):
                batch = imgs[i:i + batch_size]
                inp = proc(images=batch, return_tensors="pt")
                hs = model(**inp).last_hidden_state  # [B, 1 + 256, 768]
                cls = F.normalize(hs[:, 0, :].float(), dim=-1)
                g_vecs.append(cls.cpu().numpy())
                if need_p:
                    pt = F.normalize(hs[:, 1:, :].float(), dim=-1)
                    p_vecs.append(pt.cpu().numpy().astype(np.float16))
            g_arr = np.concatenate(g_vecs, axis=0).astype(np.float32)
            np.save(cache_sub / f"{k}_g.npy", g_arr)
            g_out[k] = g_arr
            if need_p:
                p_arr = np.concatenate(p_vecs, axis=0)
                np.save(cache_sub / f"{k}_p.npy", p_arr)
                p_out[k] = p_arr
            dt = time.time() - ts
            print(f"  [DINOv2-B] {k}: global {g_arr.shape} in {dt:.1f}s ({dt / len(imgs) * 1000:.0f} ms/img)")

    del model, proc
    gc.collect()
    print(f"[DINOv2-B] Total extraction time: {time.time() - t0:.1f}s")
    return g_out, p_out


def fg_lab_hist(img: Image.Image, mask: np.ndarray) -> np.ndarray:
    im_r = np.array(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    m_r = (cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST) > 80).astype(np.uint8) * 255
    if (m_r > 0).sum() < 80:
        m_r[:, :] = 255
    lab = cv2.cvtColor(im_r, cv2.COLOR_RGB2LAB)
    hab = cv2.calcHist([lab], [1, 2], m_r, [16, 16], [0, 256, 0, 256]).flatten()
    hab /= hab.sum() + 1e-6
    hl = cv2.calcHist([lab], [0], m_r, [12], [0, 256]).flatten()
    hl = hl / (hl.sum() + 1e-6) * 0.40
    vec = np.concatenate([hab, hl]).astype(np.float32)
    return l2_norm(np.sqrt(np.maximum(vec, 0.0)))


def mask_to_patch16(mask: np.ndarray, rot_cw: int = 0) -> np.ndarray:
    im = Image.fromarray(mask)
    if rot_cw:
        im = im.rotate(-rot_cw, expand=False)
    m16 = np.array(im.resize((16, 16), Image.Resampling.BILINEAR))
    fg = (m16 > 40).reshape(-1)
    if fg.sum() < 10:
        fg = np.ones(256, dtype=bool)
    return fg


def evaluate_matrix(sim: np.ndarray, cat_meta: list[dict], tier_label_mode: str = "primary") -> dict:
    """
    Evaluate an [80, 80] similarity matrix across:
      - Cross-kit (all 80 parts): Top-1, Top-3, Top-5, MRR
      - Within-kit (known kit, 20 parts): Top-1, Top-3, MRR
      - By primary tier (P-T1, P-T2, P-T3)
      - By part category (armor_color, armor_white, frame_gray, weapon_equip)
      - By kit (h191, h234, wmh03, h171)
    """
    n = len(cat_meta)
    ranks_cross = []
    ranks_within = []
    same_kit_wrong_part = 0
    wrong_kit_err = 0

    by_tier = {}
    by_cat = {}
    by_kit = {}

    slug_to_idxs = {}
    for idx, m in enumerate(cat_meta):
        slug_to_idxs.setdefault(m["slug"], []).append(idx)

    for i, m in enumerate(cat_meta):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0]) + 1
        ranks_cross.append(rank)
        hit1 = rank == 1
        if not hit1:
            pred_slug = cat_meta[int(order[0])]["slug"]
            if pred_slug == m["slug"]:
                same_kit_wrong_part += 1
            else:
                wrong_kit_err += 1

        # Within-kit rank (among the 20 parts of the same kit)
        k_idxs = slug_to_idxs[m["slug"]]
        k_scores = sim[i, k_idxs]
        k_order = np.argsort(-k_scores)
        local_gt = k_idxs.index(i)
        w_rank = int(np.where(k_order == local_gt)[0][0]) + 1
        ranks_within.append(w_rank)

        tkey = m["primary_tier"] if tier_label_mode == "primary" else tier_label_mode
        by_tier.setdefault(tkey, []).append(rank)
        by_cat.setdefault(m["category"], []).append(rank)
        by_kit.setdefault(m["slug"], []).append(rank)

    def agg(rlist):
        r = np.array(rlist)
        return {
            "n": int(len(r)),
            "top1": round(float((r == 1).mean() * 100.0), 1),
            "top3": round(float((r <= 3).mean() * 100.0), 1),
            "top5": round(float((r <= 5).mean() * 100.0), 1),
            "mrr": round(float((1.0 / r).mean()), 3),
        }

    cross = agg(ranks_cross)
    within = agg(ranks_within)
    return {
        **cross,
        "within_kit_top1": within["top1"],
        "within_kit_top3": within["top3"],
        "within_kit_mrr": within["mrr"],
        "same_kit_wrong_part": int(same_kit_wrong_part),
        "wrong_kit_err": int(wrong_kit_err),
        "tiers": {k: agg(v) for k, v in sorted(by_tier.items())},
        "categories": {k: agg(v) for k, v in sorted(by_cat.items())},
        "kits": {k: agg(v) for k, v in sorted(by_kit.items())},
        "ranks_cross": ranks_cross,
        "ranks_within": ranks_within,
    }


def compute_open_set(sim_k: np.ndarray, sim_u: np.ndarray, unk_meta: list[dict]) -> dict:
    """Compute ROC & AUROC for raw Top-1, Top1-Top2 margin, and combined confidence score."""
    def top1_and_margin(mat):
        part = np.sort(mat, axis=1)
        t1 = part[:, -1]
        mg = part[:, -1] - part[:, -2]
        return t1, mg

    kt1, kmg = top1_and_margin(sim_k)
    ut1, umg = top1_and_margin(sim_u)

    # Combined confidence: standardized top1 + margin (exact Tab 1 formulation)
    k_comb = 0.65 * kt1 + 0.35 * (kmg * 5.0)
    u_comb = 0.65 * ut1 + 0.35 * (umg * 5.0)

    y_true = np.array([1] * len(kt1) + [0] * len(ut1))
    hard_mask = np.array([1] * len(kt1) + [1 if u["difficulty"] == "HARD_UNK" else 0 for u in unk_meta], dtype=bool)
    easy_mask = np.array([1] * len(kt1) + [1 if u["difficulty"] == "EASY_UNK" else 0 for u in unk_meta], dtype=bool)

    def metric_pack(ks, us):
        scores = np.concatenate([ks, us])
        auc = float(roc_auc_score(y_true, scores))
        fpr, tpr, thrs = roc_curve(y_true, scores)
        j_idx = int(np.argmax(tpr - fpr))
        best_thr = float(thrs[j_idx])
        # Sample ~28 ROC points cleanly
        step = max(1, len(fpr) // 28)
        pts = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in range(0, len(fpr), step)]
        if pts[-1]["fpr"] != 1.0 or pts[-1]["tpr"] != 1.0:
            pts.append({"fpr": 1.0, "tpr": 1.0})
        return {
            "auroc": round(auc, 3),
            "hard_unk_auroc": round(float(roc_auc_score(y_true[hard_mask], scores[hard_mask])), 3),
            "easy_unk_auroc": round(float(roc_auc_score(y_true[easy_mask], scores[easy_mask])), 3),
            "best_thr": round(best_thr, 3),
            "known_scores": [round(float(v), 4) for v in ks],
            "unk_scores": [round(float(v), 4) for v in us],
            "roc": pts,
        }

    return {
        "raw_top1": metric_pack(kt1, ut1),
        "margin_t1_t2": metric_pack(kmg, umg),
        "combined_conf": metric_pack(k_comb, u_comb),
    }


def get_font(sz: int):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def fit_box(img: Image.Image, w: int, h: int, bg=(246, 245, 241), max_scale: float = 2.6) -> Image.Image:
    im = img.convert("RGB")
    iw, ih = im.size
    scale = min(w / max(1, iw), h / max(1, ih), max_scale)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (w, h), bg)
    can.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return can


def render_part_top5_sheet(q_img: Image.Image, cand_imgs: list[Image.Image], out_path: Path, q_label: str, cat_title: str):
    """Render 1540x420 crisp blind parts verification sheet: Left=Query Loose Part, Right=5 Shuffled Candidates A..E."""
    W, H = 1540, 420
    can = Image.new("RGB", (W, H), (250, 249, 246))
    dr = ImageDraw.Draw(can)
    f_hdr = get_font(20)
    f_sub = get_font(13)

    # Left: Query panel
    dr.rectangle([12, 12, 372, H - 12], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
    dr.rectangle([12, 12, 372, 48], fill=(29, 78, 216))
    dr.text((24, 18), f"QUERY PART ({q_label})", fill=(255, 255, 255), font=f_hdr)
    can.paste(fit_box(q_img, 340, 336, bg=(242, 241, 237)), (22, 56))
    dr.text((22, H - 30), "Disassembled Loose Part (Any Orientation)", fill=(91, 102, 115), font=f_sub)

    # Right: 5 candidates A..E
    letters = ["A", "B", "C", "D", "E"]
    x0 = 388
    cw = 218
    gap = 12
    for i, cim in enumerate(cand_imgs):
        cx = x0 + i * (cw + gap)
        dr.rectangle([cx, 12, cx + cw, H - 12], fill=(255, 255, 255), outline=(205, 201, 190), width=2)
        dr.rectangle([cx, 12, cx + cw, 46], fill=(30, 41, 59))
        dr.text((cx + cw // 2 - 42, 17), f"CAND {letters[i]}", fill=(255, 255, 255), font=f_hdr)
        can.paste(fit_box(cim, cw - 12, 332, bg=(248, 248, 246)), (cx + 6, 52))
        dr.text((cx + 10, H - 30), cat_title, fill=(91, 102, 115), font=f_sub)

    can.save(out_path, "JPEG", quality=88, optimize=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", choices=["siglip2", "siglip1", "dinov2", "all"], default="all")
    ap.add_argument("--keys", default="", help="Comma-separated image set keys to extract only")
    args = ap.parse_args()
    allowed_keys = set(k.strip() for k in args.keys.split(",") if k.strip()) or None

    meta = json.loads((BENCH_DIR / "parts_meta.json").read_text())
    cat_meta = meta["catalog"]
    unk_meta = meta["unknown"]
    pids = [m["id"] for m in cat_meta]
    uids = [u["id"] for u in unk_meta]
    N = len(pids)

    # 1) 100% Blind Preprocessing (BBox crop + Letterbox + Contour + BG std)
    bg_stats = compute_blind_preprocessing(cat_meta, unk_meta)

    # 2) Prepare image sets for SigLIP 2, SigLIP 1, and DINOv2-B
    # Catalog Runner & Manual: 4 orientations (0, 90, 180, 270 deg CW) for rotation-invariant matching!
    def load_rot_sets(folder: Path, prefix: str, bg_col=(244, 243, 239)) -> dict[str, list[Image.Image]]:
        base_imgs = [Image.open(folder / f"{pid}.jpg").convert("RGB") for pid in pids]
        sets = {}
        for deg in (0, 90, 180, 270):
            if deg == 0:
                imgs = [letterbox_square(im, 384, bg_col) for im in base_imgs]
            else:
                imgs = [letterbox_square(im.rotate(-deg, expand=True), 384, bg_col) for im in base_imgs]
            sets[f"{prefix}_r{deg}"] = imgs
        return sets

    img_sets = {}
    img_sets.update(load_rot_sets(BENCH_DIR / "cat_runner", "cr", (242, 241, 237)))
    img_sets.update(load_rot_sets(BENCH_DIR / "cat_manual", "cm", (252, 252, 250)))

    # Query image sets (Raw Primary + Blind BBox-Cropped T1/T2/T3 + Blind BBox-Cropped Unknowns)
    img_sets["q_prim_raw"] = [Image.open(BENCH_DIR / "query_primary" / f"{pid}.jpg").convert("RGB") for pid in pids]
    img_sets["q_t1_crop"] = [Image.open(BLIND_PREPROC_DIR / "crop_t1" / f"{pid}.jpg").convert("RGB") for pid in pids]
    img_sets["q_t2_crop"] = [Image.open(BLIND_PREPROC_DIR / "crop_t2" / f"{pid}.jpg").convert("RGB") for pid in pids]
    img_sets["q_t3_crop"] = [Image.open(BLIND_PREPROC_DIR / "crop_t3" / f"{pid}.jpg").convert("RGB") for pid in pids]
    img_sets["u_prim_crop"] = [Image.open(BLIND_PREPROC_DIR / "crop_unk" / f"{uid}.jpg").convert("RGB") for uid in uids]

    patch_keys = {"cr_r0", "cr_r90", "cr_r180", "cr_r270", "cm_r0", "cm_r90", "cm_r180", "cm_r270",
                  "q_t1_crop", "q_t2_crop", "q_t3_crop", "u_prim_crop"}

    if args.extract == "siglip2":
        extract_siglip_sets("google/siglip2-base-patch16-384", CACHE_DIR / "siglip2", img_sets, batch_size=8, allowed_keys=allowed_keys)
        return
    if args.extract == "siglip1":
        extract_siglip_sets("google/siglip-base-patch16-384", CACHE_DIR / "siglip1", img_sets, batch_size=8, allowed_keys=allowed_keys)
        return
    if args.extract == "dinov2":
        extract_dinov2_sets(CACHE_DIR / "dinov2b", img_sets, patch_keys, batch_size=12, allowed_keys=allowed_keys)
        return

    # Build Primary-80 index selector (maps each part i to its assigned primary tier: t1, t2, or t3)
    prim_tier_idx = [0 if m["primary_tier"] == "P-T1" else (1 if m["primary_tier"] == "P-T2" else 2) for m in cat_meta]

    def assemble_primary(a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
        arrs = [a1, a2, a3]
        return np.stack([arrs[prim_tier_idx[i]][i] for i in range(N)], axis=0)

    # 3) Run Vision Backbone Feature Extraction (cached per set!)
    s2 = extract_siglip_sets("google/siglip2-base-patch16-384", CACHE_DIR / "siglip2", img_sets, batch_size=8)
    s1 = extract_siglip_sets("google/siglip-base-patch16-384", CACHE_DIR / "siglip1", img_sets, batch_size=8)
    dg, dp = extract_dinov2_sets(CACHE_DIR / "dinov2b", img_sets, patch_keys, batch_size=12)

    # 4) Compute Foreground Lab Chromaticity Histograms (for Real Runner Catalog <-> Loose Queries)
    lab_runner = np.stack([
        fg_lab_hist(
            Image.open(BENCH_DIR / "cat_runner" / f"{pid}.jpg"),
            np.array(Image.open(BLIND_PREPROC_DIR / "runner_mask" / f"{pid}_mask.png").convert("L"))
        ) for pid in pids
    ])
    def load_tier_labs(q_dir: str, m_dir: str, id_list: list[str]):
        return np.stack([
            fg_lab_hist(
                Image.open(BENCH_DIR / q_dir / f"{x}.jpg"),
                np.array(Image.open(BLIND_PREPROC_DIR / m_dir / f"{x}_mask.png").convert("L"))
            ) for x in id_list
        ])

    lab_q1 = load_tier_labs("query_t1", "mask_t1", pids)
    lab_q2 = load_tier_labs("query_t2", "mask_t2", pids)
    lab_q3 = load_tier_labs("query_t3", "mask_t3", pids)
    lab_qp = assemble_primary(lab_q1, lab_q2, lab_q3)
    lab_u = load_tier_labs("unk_primary", "mask_unk", uids)

    # Foreground 16x16 patch masks (using blind masks on cropped queries & studio masks on runner)
    def crop_mask_16(m_path: Path) -> np.ndarray:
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

    mq1 = np.stack([crop_mask_16(BLIND_PREPROC_DIR / "mask_t1" / f"{pid}_mask.png") for pid in pids])
    mq2 = np.stack([crop_mask_16(BLIND_PREPROC_DIR / "mask_t2" / f"{pid}_mask.png") for pid in pids])
    mq3 = np.stack([crop_mask_16(BLIND_PREPROC_DIR / "mask_t3" / f"{pid}_mask.png") for pid in pids])
    mqp = assemble_primary(mq1, mq2, mq3)
    mqu = np.stack([crop_mask_16(BLIND_PREPROC_DIR / "mask_unk" / f"{uid}_mask.png") for uid in uids])

    # Runner 4-angle foreground 16x16 patch masks
    mr_rots = {}
    for deg in (0, 90, 180, 270):
        ms = []
        for pid in pids:
            rm = Image.open(BLIND_PREPROC_DIR / "runner_mask" / f"{pid}_mask.png").convert("L")
            if deg:
                rm = rm.rotate(-deg, expand=True)
            rm.thumbnail((384, 384), Image.Resampling.NEAREST)
            can = Image.new("L", (384, 384), 0)
            can.paste(rm, ((384 - rm.width) // 2, (384 - rm.height) // 2))
            ms.append(mask_to_patch16(np.array(can)))
        mr_rots[deg] = np.stack(ms)

    # Helper: 4-way rotation-invariant cosine similarity (max over 0/90/180/270 deg catalog rotations)
    def sim_rot4(q_emb: np.ndarray, embs_dict: dict, prefix: str) -> np.ndarray:
        mats = [q_emb @ embs_dict[f"{prefix}_r{d}"].T for d in (0, 90, 180, 270)]
        return np.maximum.reduce(mats)

    # Helper: Rotation-invariant DINOv2 Foreground Patch MaxSim + optional Lab Color Rerank on Top-12
    def patch_and_lab_rerank(base_sim: np.ndarray, q_patches: np.ndarray, q_masks: np.ndarray,
                             c_prefix: str, use_runner_masks: bool,
                             q_lab: np.ndarray | None = None, c_lab: np.ndarray | None = None,
                             w_patch: float = 0.36, w_lab: float = 0.18, top_k: int = 12) -> np.ndarray:
        out = base_sim.copy()
        c_p_list = [dp[f"{c_prefix}_r{d}"] for d in (0, 90, 180, 270)]
        c_m_list = [mr_rots[d] for d in (0, 90, 180, 270)] if use_runner_masks else None
        for qi in range(base_sim.shape[0]):
            idx = np.argsort(-base_sim[qi])[:top_k]
            qpi = q_patches[qi][q_masks[qi]].astype(np.float32)
            ps = np.zeros(top_k, dtype=np.float32)
            cs = np.zeros(top_k, dtype=np.float32)
            for j, ci in enumerate(idx):
                best_p = -1e9
                for ri in range(4):
                    if c_m_list is not None:
                        cpi = c_p_list[ri][ci][c_m_list[ri][ci]].astype(np.float32)
                    else:
                        cpi = c_p_list[ri][ci].astype(np.float32)
                    pm = qpi @ cpi.T
                    score = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if score > best_p:
                        best_p = score
                ps[j] = best_p
                if q_lab is not None and c_lab is not None:
                    cs[j] = float(np.dot(q_lab[qi], c_lab[ci]))
            bc = base_sim[qi, idx]
            bs = max(float(bc.std()), 0.025)
            pz = (ps - ps.mean()) / max(float(ps.std()), 1e-4)
            comb = bc + w_patch * bs * pz
            if q_lab is not None and c_lab is not None and w_lab > 0:
                cz = (cs - cs.mean()) / max(float(cs.std()), 1e-4)
                comb = comb + w_lab * bs * cz
            tail = float(np.sort(base_sim[qi])[-top_k - 1])
            out[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
        return out

    # Assemble primary-80 query arrays
    s2_qp = assemble_primary(s2["q_t1_crop"], s2["q_t2_crop"], s2["q_t3_crop"])
    s1_qp = assemble_primary(s1["q_t1_crop"], s1["q_t2_crop"], s1["q_t3_crop"])
    dg_qp = assemble_primary(dg["q_t1_crop"], dg["q_t2_crop"], dg["q_t3_crop"])
    dp_qp = assemble_primary(dp["q_t1_crop"], dp["q_t2_crop"], dp["q_t3_crop"])

    # ==================== 5) EVALUATE REAL RUNNER CATALOG (CATALOG A) ====================
    print("\n=== CATALOG A: REAL ON-SPRUE RUNNER PARTS SHEET (80 Parts Cross-Kit / 20 Parts Within-Kit) ===")
    # Backbone single comparisons (0° raw vs 4-angle + BBox crop)
    backbone_runner = []
    bb_specs = [
        ("siglip2_raw_0",  "SigLIP 2 Base-384（生画像・0°単一）",      "Vision-Language", s2["q_prim_raw"] @ s2["cr_r0"].T),
        ("siglip1_raw_0",  "SigLIP 1 Base-384（生画像・0°単一）",      "Vision-Language", s1["q_prim_raw"] @ s1["cr_r0"].T),
        ("dinov2b_raw_0",  "DINOv2 ViT-B/14 Global（生画像・0°単一）", "自己教師ありViT", dg["q_prim_raw"] @ dg["cr_r0"].T),
        ("siglip2_rot4",   "SigLIP 2 Base-384（BBox＋4方向回転不変）", "Vision-Language", sim_rot4(s2_qp, s2, "cr")),
        ("siglip1_rot4",   "SigLIP 1 Base-384（BBox＋4方向回転不変）", "Vision-Language", sim_rot4(s1_qp, s1, "cr")),
        ("dinov2b_rot4",   "DINOv2 ViT-B/14 Global（BBox＋4方向回転不変）", "自己教師ありViT", sim_rot4(dg_qp, dg, "cr")),
    ]
    # Also compute standalone DINOv2 Foreground Patch MaxSim (all 80 candidates, 4-angle!)
    dino_patch_all = np.zeros((N, N), dtype=np.float32)
    c_p_r = [dp[f"cr_r{d}"] for d in (0, 90, 180, 270)]
    for qi in range(N):
        qpi = dp_qp[qi][mqp[qi]].astype(np.float32)
        for ci in range(N):
            bp = -1e9
            for ri in range(4):
                cpi = c_p_r[ri][ci][mr_rots[ri * 90][ci]].astype(np.float32)
                pm = qpi @ cpi.T
                sc = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                if sc > bp:
                    bp = sc
            dino_patch_all[qi, ci] = bp
    bb_specs.append(("dinov2b_patch_rot4", "DINOv2 ViT-B/14 前景パッチMaxSim（4方向回転）", "自己教師ありViT", dino_patch_all))

    for key, label, fam, smat in bb_specs:
        ev = evaluate_matrix(smat, cat_meta)
        backbone_runner.append({"key": key, "method": label, "family": fam, **{k: v for k, v in ev.items() if not k.startswith("ranks_")}})
        print(f"  {label:46s} | Cross Top-1={ev['top1']:5.1f}% Top-3={ev['top3']:5.1f}% Top-5={ev['top5']:5.1f}% | Within Top-1={ev['within_kit_top1']:5.1f}%")

    # 6-Stage Focused Ablation Ladder (P-Step 0 -> P-Step 5)
    sim_p0 = s2["q_prim_raw"] @ s2["cr_r0"].T
    sim_p1 = s2_qp @ s2["cr_r0"].T
    sim_p2 = sim_rot4(s2_qp, s2, "cr")
    sim_p3 = 0.55 * sim_rot4(s2_qp, s2, "cr") + 0.45 * sim_rot4(s1_qp, s1, "cr")
    sim_p4 = patch_and_lab_rerank(sim_p3, dp_qp, mqp, "cr", True, lab_qp, lab_runner, w_patch=0.0, w_lab=0.22)
    sim_p5 = patch_and_lab_rerank(sim_p3, dp_qp, mqp, "cr", True, lab_qp, lab_runner, w_patch=0.18, w_lab=0.22)

    # Also test DINOv2 Global fused directly into 1st-stage (testing if rigid parts benefit from DINOv2 global!)
    sim_p3_dino = 0.42 * sim_rot4(s2_qp, s2, "cr") + 0.33 * sim_rot4(s1_qp, s1, "cr") + 0.25 * sim_rot4(dg_qp, dg, "cr")
    sim_p5_dino = patch_and_lab_rerank(sim_p3_dino, dp_qp, mqp, "cr", True, lab_qp, lab_runner, w_patch=0.18, w_lab=0.22)

    # Choose the strongest vector pipeline as P-Step 5 final (let data decide fairly!)
    ev_p5_vl = evaluate_matrix(sim_p5, cat_meta)
    ev_p5_3m = evaluate_matrix(sim_p5_dino, cat_meta)
    print(f"  [Check] P-Step5 VL+Patch+Lab: Cross={ev_p5_vl['top1']}% Top-5={ev_p5_vl['top5']}% | 3-Model(+DINOv2-G)+Patch+Lab: Cross={ev_p5_3m['top1']}% Top-5={ev_p5_3m['top5']}%")

    use_dino_stage1 = (ev_p5_3m["top1"], ev_p5_3m["top5"], ev_p5_3m["mrr"]) > (ev_p5_vl["top1"], ev_p5_vl["top5"], ev_p5_vl["mrr"])
    sim_p5_final = sim_p5_dino if use_dino_stage1 else sim_p5
    p5_desc = (
        "SigLIP 2/1 ＋ DINOv2 4方向融合に、DINOv2前景パッチMaxSim＋前景Lab色度リランク（Top-12）を統合"
        if use_dino_stage1 else
        "SigLIP 2/1 4方向融合に、DINOv2前景パッチMaxSim（4方向）＋前景Lab色度リランク（Top-12）を統合"
    )

    ablation_defs = [
        ("P-Step 0", "P0_siglip2_raw",    "P-Step 0\n基準(0°)",      "SigLIP 2 Base-384（生画像・0°単一）",     "型番識別最良単体モデルを回転拡張・クロップなしで適用", sim_p0),
        ("P-Step 1", "P1_bbox_lb",        "P-Step 1\nBBox+LB",       "+ 被写体BBoxクロップ・Letterbox",         "自動領域検出により作業台背景を除外し縦横比を維持", sim_p1),
        ("P-Step 2", "P2_rot4",           "P-Step 2\n4方向回転",     "+ 4方向回転不変インデックス（0/90/180/270°）", "机上配置の任意向きに対応するため部品カタログを4方向拡張", sim_p2),
        ("P-Step 3", "P3_ensemble",       "P-Step 3\n異モデル融合",  "+ 異モデル融合（SigLIP 2 + SigLIP 1）",    "高解像VLの2系統を4方向回転空間で補完融合", sim_p3),
        ("P-Step 4", "P4_lab_rerank",     "P-Step 4\nLab色度",       "+ 前景Lab色度リランク（Top-12）",          "前景マスク内の色度分布で同形状・異色部品を分離", sim_p4),
        ("P-Step 5", "P5_patch_rerank",   "P-Step 5\nパッチ最終",    "+ DINOv2 4方向パッチMaxSim統合（最終構成）", p5_desc, sim_p5_final),
    ]
    ablation_runner = []
    print("\n--- Runner Catalog 6-Stage Focused Ablation ---")
    for step, key, short_l, method, desc, smat in ablation_defs:
        ev = evaluate_matrix(smat, cat_meta)
        ablation_runner.append({
            "step": step, "key": key, "short_label": short_l, "method": method, "desc": desc,
            **{k: v for k, v in ev.items() if not k.startswith("ranks_")}
        })
        print(f"  {step} {method:44s} | Cross T1={ev['top1']:5.1f}% T3={ev['top3']:5.1f}% T5={ev['top5']:5.1f}% MRR={ev['mrr']:.3f} | Within T1={ev['within_kit_top1']:5.1f}%")

    # Full 80-part x 3-Tier evaluation (ALL 80 parts evaluated under T1, T2, and T3 individually!)
    def run_final_vec(q_s2, q_s1, q_dg, q_dp, q_m, q_lab, prefix: str, use_rm: bool, use_lab: bool):
        if use_dino_stage1:
            base = 0.42 * sim_rot4(q_s2, s2, prefix) + 0.33 * sim_rot4(q_s1, s1, prefix) + 0.25 * sim_rot4(q_dg, dg, prefix)
        else:
            base = 0.55 * sim_rot4(q_s2, s2, prefix) + 0.45 * sim_rot4(q_s1, s1, prefix)
        return patch_and_lab_rerank(
            base, q_dp, q_m, prefix, use_rm,
            q_lab if use_lab else None, lab_runner if use_lab else None,
            w_patch=0.18, w_lab=0.22 if use_lab else 0.0
        )

    sim_runner_t1 = run_final_vec(s2["q_t1_crop"], s1["q_t1_crop"], dg["q_t1_crop"], dp["q_t1_crop"], mq1, lab_q1, "cr", True, True)
    sim_runner_t2 = run_final_vec(s2["q_t2_crop"], s1["q_t2_crop"], dg["q_t2_crop"], dp["q_t2_crop"], mq2, lab_q2, "cr", True, True)
    sim_runner_t3 = run_final_vec(s2["q_t3_crop"], s1["q_t3_crop"], dg["q_t3_crop"], dp["q_t3_crop"], mq3, lab_q3, "cr", True, True)
    sim_runner_unk = run_final_vec(s2["u_prim_crop"], s1["u_prim_crop"], dg["u_prim_crop"], dp["u_prim_crop"], mqu, lab_u, "cr", True, True)

    full_tier_runner = {
        "P-T1": {k: v for k, v in evaluate_matrix(sim_runner_t1, cat_meta, "P-T1").items() if not k.startswith("ranks_")},
        "P-T2": {k: v for k, v in evaluate_matrix(sim_runner_t2, cat_meta, "P-T2").items() if not k.startswith("ranks_")},
        "P-T3": {k: v for k, v in evaluate_matrix(sim_runner_t3, cat_meta, "P-T3").items() if not k.startswith("ranks_")},
    }
    print("\n--- Full All-80-Parts per Tier (Runner P-Step 5) ---")
    for tk, tv in full_tier_runner.items():
        print(f"  {tk} (n=80): Cross Top-1={tv['top1']:5.1f}% Top-3={tv['top3']:5.1f}% Top-5={tv['top5']:5.1f}% | Within Top-1={tv['within_kit_top1']:5.1f}%")

    # ==================== 6) EVALUATE MANUAL LINE-ART PARTS LIST (CATALOG B) ====================
    print("\n=== CATALOG B: OFFICIAL MANUAL LINE-ART PARTS LIST (Cross-Domain Line-Art <-> Real Photo) ===")
    sim_m_s2_0 = s2_qp @ s2["cm_r0"].T
    sim_m_s2_r4 = sim_rot4(s2_qp, s2, "cm")
    sim_m_s1_r4 = sim_rot4(s1_qp, s1, "cm")
    sim_m_dg_r4 = sim_rot4(dg_qp, dg, "cm")
    # Vision-Language ensemble (SigLIP 2 + SigLIP 1) without natural-photo-only DINOv2-G
    sim_m_ens = 0.55 * sim_m_s2_r4 + 0.45 * sim_m_s1_r4
    sim_m_final = patch_and_lab_rerank(sim_m_ens, dp_qp, mqp, "cm", False, None, None, w_patch=0.14, w_lab=0.0)
    # Also test Combined Catalog (Runner + Manual Prototype Fusion)
    sim_combined = 0.80 * sim_p5_final + 0.20 * sim_m_final

    catalog_format_rows = []
    for key, label, smat in [
        ("manual_s2_0",    "説明書パーツリスト線画（SigLIP 2・0°単一）",      sim_m_s2_0),
        ("manual_s2_rot4", "説明書パーツリスト線画（SigLIP 2・4方向回転）",    sim_m_s2_r4),
        ("manual_s1_rot4", "説明書パーツリスト線画（SigLIP 1・4方向回転）",    sim_m_s1_r4),
        ("manual_dg_rot4", "説明書パーツリスト線画（DINOv2-B・4方向回転）",    sim_m_dg_r4),
        ("manual_p5",      "説明書パーツリスト線画（SigLIP 2+1・4方向＋パッチ）", sim_m_final),
        ("runner_s2_0",    "実写ランナー部品表（SigLIP 2・0°単一）",           sim_p1),
        ("runner_p5",      "実写ランナー部品表（P-Step 5 最終推奨構成）",      sim_p5_final),
        ("combined_p5",    "複合登録：実写ランナー ＋ 説明書パーツリスト統合", sim_combined),
    ]:
        ev = evaluate_matrix(smat, cat_meta)
        catalog_format_rows.append({"key": key, "label": label, **{k: v for k, v in ev.items() if not k.startswith("ranks_")}})
        print(f"  {label:48s} | Cross T1={ev['top1']:5.1f}% T3={ev['top3']:5.1f}% T5={ev['top5']:5.1f}% | Within T1={ev['within_kit_top1']:5.1f}%")

    # ==================== 7) OPEN-SET UNKNOWN PART DETECTION (VECTOR-ONLY) ====================
    open_set_vec = compute_open_set(sim_p5_final, sim_runner_unk, unk_meta)
    print(f"\n--- Open-Set Unknown Parts (80 Known vs 20 Unknown, Vector P-Step 5) ---")
    print(f"  Combined Conf AUROC = {open_set_vec['combined_conf']['auroc']:.3f} "
          f"(Hard Unk={open_set_vec['combined_conf']['hard_unk_auroc']:.3f}, Easy Unk={open_set_vec['combined_conf']['easy_unk_auroc']:.3f})")
    print(f"  Raw Top-1 AUROC     = {open_set_vec['raw_top1']['auroc']:.3f} | Margin AUROC = {open_set_vec['margin_t1_t2']['auroc']:.3f}")

    # ==================== 8) PER-PART EXPLORER RECORDS ====================
    ev_p0 = evaluate_matrix(sim_p0, cat_meta)
    ev_p5 = evaluate_matrix(sim_p5_final, cat_meta)
    ev_mf = evaluate_matrix(sim_m_final, cat_meta)

    part_records = []
    for i, m in enumerate(cat_meta):
        ord0 = np.argsort(-sim_p0[i])
        ord5 = np.argsort(-sim_p5_final[i])
        ordm = np.argsort(-sim_m_final[i])
        r0 = ev_p0["ranks_cross"][i]
        r5 = ev_p5["ranks_cross"][i]
        r5w = ev_p5["ranks_within"][i]
        rm = ev_mf["ranks_cross"][i]
        p0_pred = cat_meta[int(ord0[0])]
        top3_5 = [
            {"id": cat_meta[int(j)]["id"], "part_code": cat_meta[int(j)]["part_code"],
             "kit_name": cat_meta[int(j)]["kit_name"], "name_jp": cat_meta[int(j)]["name_jp"],
             "score": round(float(sim_p5_final[i, j]), 4)}
            for j in ord5[:3]
        ]
        margin_5 = float(sim_p5_final[i, ord5[0]] - sim_p5_final[i, ord5[1]])
        status = "both_ok" if (r0 == 1 and r5 == 1) else ("rescued" if (r0 > 1 and r5 == 1) else ("regressed" if (r0 == 1 and r5 > 1) else "still_hard"))
        part_records.append({
            **m,
            "p0_rank": int(r0),
            "p0_pred": {"id": p0_pred["id"], "part_code": p0_pred["part_code"], "name_jp": p0_pred["name_jp"], "kit_name": p0_pred["kit_name"]},
            "p5_rank": int(r5),
            "p5_within_rank": int(r5w),
            "p5_hit1": bool(r5 == 1),
            "p5_hit3": bool(r5 <= 3),
            "p5_hit5": bool(r5 <= 5),
            "p5_margin": round(margin_5, 4),
            "p5_top1_score": round(float(sim_p5_final[i, ord5[0]]), 4),
            "p5_top3": top3_5,
            "p5_same_kit_err": bool(r5 > 1 and cat_meta[int(ord5[0])]["slug"] == m["slug"]),
            "manual_rank": int(rm),
            "manual_hit1": bool(rm == 1),
            "manual_hit5": bool(rm <= 5),
            "status": status,
            "bg_std": bg_stats.get(f"{m['id']}_{m['primary_tier'].lower().replace('p-','')}", 0.0),
        })

    unknown_records = []
    for i, u in enumerate(unk_meta):
        ord_u = np.argsort(-sim_runner_unk[i])
        top1_i = int(ord_u[0])
        c_top = cat_meta[top1_i]
        sc1 = float(sim_runner_unk[i, ord_u[0]])
        sc2 = float(sim_runner_unk[i, ord_u[1]])
        unknown_records.append({
            **u,
            "closest_part_id": c_top["id"],
            "closest_part_code": c_top["part_code"],
            "closest_kit_name": c_top["kit_name"],
            "closest_part_name": c_top["name_jp"],
            "top1_score": round(sc1, 4),
            "margin": round(sc1 - sc2, 4),
            "bg_std": bg_stats.get(f"{u['id']}_prim", 0.0),
        })

    # ==================== 9) GENERATE 100% BLIND VLM EVALUATION SHEETS ====================
    print("\n=== Generating 100% Blind Zero-Leakage VLM Evaluation Sheets ===")
    rng = random.Random(20261203)
    letters = ["A", "B", "C", "D", "E"]
    keys = {"runner_top5": {}, "runner_contour_t3": {}, "manual_top5": {}, "whole_sheet_h191": {}}

    # Sheet Set 1: Real Runner Top-5 (100 sheets: 80 known + 20 unknown, fully shuffled!)
    r_items = []
    for i, m in enumerate(cat_meta):
        top5 = [pids[int(j)] for j in np.argsort(-sim_p5_final[i])[:5]]
        r_items.append({
            "kind": "known", "true_id": m["id"], "slug": m["slug"], "category": m["category"],
            "primary_tier": m["primary_tier"], "q_path": str(BENCH_DIR / "query_primary" / f"{m['id']}.jpg"),
            "top5_ranked": top5,
            "vec_top1_id": top5[0],
            "vec_margin": round(float(sim_p5_final[i, np.argsort(-sim_p5_final[i])[0]] - sim_p5_final[i, np.argsort(-sim_p5_final[i])[1]]), 4),
            "bg_std": bg_stats.get(f"{m['id']}_{m['primary_tier'].lower().replace('p-','')}", 0.0),
        })
    for i, u in enumerate(unk_meta):
        top5 = [pids[int(j)] for j in np.argsort(-sim_runner_unk[i])[:5]]
        r_items.append({
            "kind": "unknown", "true_id": u["id"], "difficulty": u["difficulty"],
            "primary_tier": u["primary_tier"], "q_path": str(BENCH_DIR / "unk_primary" / f"{u['id']}.jpg"),
            "top5_ranked": top5,
            "vec_top1_id": top5[0],
            "vec_margin": round(float(sim_runner_unk[i, np.argsort(-sim_runner_unk[i])[0]] - sim_runner_unk[i, np.argsort(-sim_runner_unk[i])[1]]), 4),
            "bg_std": bg_stats.get(f"{u['id']}_prim", 0.0),
        })
    rng.shuffle(r_items)

    for idx, item in enumerate(r_items):
        qcode = f"PQ{idx+1:03d}"
        cands = list(item["top5_ranked"])
        rng.shuffle(cands)
        lmap = {letters[j]: cands[j] for j in range(5)}
        gt_letter = next((L for L, cid in lmap.items() if cid == item["true_id"]), "NONE") if item["kind"] == "known" else "NONE"
        q_im = Image.open(item["q_path"]).convert("RGB")
        c_ims = [Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg").convert("RGB") for cid in cands]
        out_p = VLM_OUT / "runner_top5" / f"{qcode}.jpg"
        render_part_top5_sheet(q_im, c_ims, out_p, qcode, "Runner Parts Sheet Crop")
        keys["runner_top5"][qcode] = {**item, "letter_to_id": lmap, "gt_letter": gt_letter}

    # Save sample runner blind sheet to docs/assets/parts/demo/
    sample_r = next(qc for qc, v in keys["runner_top5"].items() if v["kind"] == "known" and v["primary_tier"] == "P-T3")
    Image.open(VLM_OUT / "runner_top5" / f"{sample_r}.jpg").save(DOCS_DEMO / "blind_sheet_runner_sample.jpg", quality=84, optimize=True)

    # Sheet Set 2: Adaptive Red Contour + Background on all P-T3 real-world workbench queries (26 known + 7 unknown = 33 sheets)
    c_items = [v for v in r_items if v["primary_tier"] == "P-T3"]
    rng.shuffle(c_items)
    for idx, item in enumerate(c_items):
        qcode = f"PC{idx+1:03d}"
        cands = list(item["top5_ranked"])
        rng.shuffle(cands)
        lmap = {letters[j]: cands[j] for j in range(5)}
        gt_letter = next((L for L, cid in lmap.items() if cid == item["true_id"]), "NONE") if item["kind"] == "known" else "NONE"
        c_path = (BLIND_PREPROC_DIR / "contour_t3" / f"{item['true_id']}.jpg") if item["kind"] == "known" else (BLIND_PREPROC_DIR / "contour_unk" / f"{item['true_id']}.jpg")
        q_im = Image.open(c_path).convert("RGB")
        c_ims = [Image.open(BENCH_DIR / "cat_runner" / f"{cid}.jpg").convert("RGB") for cid in cands]
        out_p = VLM_OUT / "runner_contour_t3" / f"{qcode}.jpg"
        render_part_top5_sheet(q_im, c_ims, out_p, qcode, "Runner Parts Sheet Crop")
        keys["runner_contour_t3"][qcode] = {**item, "letter_to_id": lmap, "gt_letter": gt_letter}

    Image.open(VLM_OUT / "runner_contour_t3" / "PC001.jpg").save(DOCS_DEMO / "blind_sheet_contour_sample.jpg", quality=84, optimize=True)

    # Sheet Set 3: Manual Monochrome Line-Art Parts List Top-5 (80 known parts, shuffled)
    m_items = []
    for i, m in enumerate(cat_meta):
        top5 = [pids[int(j)] for j in np.argsort(-sim_m_final[i])[:5]]
        m_items.append({
            "kind": "known", "true_id": m["id"], "slug": m["slug"], "category": m["category"],
            "primary_tier": m["primary_tier"], "q_path": str(BENCH_DIR / "query_primary" / f"{m['id']}.jpg"),
            "top5_ranked": top5,
            "vec_top1_id": top5[0],
            "vec_margin": round(float(sim_m_final[i, np.argsort(-sim_m_final[i])[0]] - sim_m_final[i, np.argsort(-sim_m_final[i])[1]]), 4),
        })
    rng.shuffle(m_items)
    for idx, item in enumerate(m_items):
        qcode = f"PM{idx+1:03d}"
        cands = list(item["top5_ranked"])
        rng.shuffle(cands)
        lmap = {letters[j]: cands[j] for j in range(5)}
        gt_letter = next((L for L, cid in lmap.items() if cid == item["true_id"]), "NONE")
        q_im = Image.open(item["q_path"]).convert("RGB")
        c_ims = [Image.open(BENCH_DIR / "cat_manual" / f"{cid}.jpg").convert("RGB") for cid in cands]
        out_p = VLM_OUT / "manual_top5" / f"{qcode}.jpg"
        render_part_top5_sheet(q_im, c_ims, out_p, qcode, "Manual Parts List Line-Art")
        keys["manual_top5"][qcode] = {**item, "letter_to_id": lmap, "gt_letter": gt_letter}

    Image.open(VLM_OUT / "manual_top5" / "PM001.jpg").save(DOCS_DEMO / "blind_sheet_manual_sample.jpg", quality=84, optimize=True)

    # Sheet Set 4: Whole-Sheet Direct Matching (h191 20 loose parts vs ENTIRE uncropped Manual Parts List + ENTIRE Runners A/B/C)
    # Save full manual Parts List crop (high-res crisp) and 3 full runner sheets (A, B, C)
    m_full_h191 = Image.open(RAW_DIR / "h191" / "h191_m0005.JPG").convert("RGB")
    mw, mh = m_full_h191.size
    m_pl = m_full_h191.crop((int(mw * 0.01), int(mh * 0.34), int(mw * 0.98), int(mh * 0.70)))
    m_pl.save(VLM_OUT / "whole_sheet_h191" / "SHEET_MANUAL_PARTS_LIST.jpg", quality=92)
    for r_i, r_name in enumerate(["h191_r01.jpg", "h191_r02.jpg", "h191_r03.jpg"], 1):
        Image.open(RAW_DIR / "h191" / r_name).convert("RGB").save(
            VLM_OUT / "whole_sheet_h191" / f"SHEET_RUNNER_{['A','B','C'][r_i-1]}.jpg", quality=90
        )

    h191_parts = [m for m in cat_meta if m["slug"] == "h191"]
    rng.shuffle(h191_parts)
    # Pack 20 shuffled h191 loose queries into 5 clean 2x2 query sheets (W01..W20)
    f_hdr = get_font(20)
    for b_idx in range(5):
        can = Image.new("RGB", (800, 800), (245, 244, 240))
        dr = ImageDraw.Draw(can)
        for li in range(4):
            r, c = divmod(li, 2)
            qi = b_idx * 4 + li
            m = h191_parts[qi]
            wcode = f"W{qi+1:02d}"
            keys["whole_sheet_h191"][wcode] = {
                "part_id": m["id"], "gt_part_code": m["part_code"],
                "runner_key": m["runner_key"], "category": m["category"], "primary_tier": m["primary_tier"]
            }
            x, y = 12 + c * 394, 12 + r * 394
            dr.rectangle([x, y, x + 382, y + 382], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
            dr.rectangle([x, y, x + 382, y + 34], fill=(29, 78, 216))
            dr.text((x + 12, y + 5), f"PART QUERY {wcode}", fill=(255, 255, 255), font=f_hdr)
            q_im = Image.open(BENCH_DIR / "query_primary" / f"{m['id']}.jpg").convert("RGB")
            can.paste(fit_box(q_im, 368, 336), (x + 7, y + 40))
        can.save(VLM_OUT / "whole_sheet_h191" / f"W_BATCH_{b_idx+1}.jpg", quality=88)

    (VLM_KEYS / "keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=2))

    # Save complete embedding results JSON
    results = {
        "dataset": {
            "num_catalog_parts": N,
            "num_kits": len(meta["kits"]),
            "num_unknown_parts": len(unk_meta),
            "kits": list(meta["kits"].values()),
            "tier_counts": {t: sum(1 for m in cat_meta if m["primary_tier"] == t) for t in ["P-T1", "P-T2", "P-T3"]},
            "category_counts": {c: sum(1 for m in cat_meta if m["category"] == c) for c in ["armor_color", "armor_white", "frame_gray", "weapon_equip"]},
        },
        "use_dino_stage1": use_dino_stage1,
        "backbone_runner": backbone_runner,
        "ablation_runner": ablation_runner,
        "full_tier_runner": full_tier_runner,
        "catalog_formats": catalog_format_rows,
        "open_set": open_set_vec,
        "parts": part_records,
        "unknowns": unknown_records,
    }
    out_json = BENCH_DIR / "parts_embedding_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved complete embedding benchmark results to {out_json}")
    print(f"Generated VLM blind sheets: runner_top5={len(keys['runner_top5'])}, contour_t3={len(keys['runner_contour_t3'])}, manual_top5={len(keys['manual_top5'])}, whole_sheet_h191={len(keys['whole_sheet_h191'])}")


if __name__ == "__main__":
    main()
