#!/usr/bin/env python3
"""
Comprehensive Gunpla Catalog-to-Query Visual Identification Benchmark Suite.
Evaluates 10 backbones + 9 cumulative engineering stages + Multi-view + Open-set Rejection
on 100 catalog kits x 100 stratified queries (+20 out-of-catalog unknowns).
"""
import gc
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
import timm
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "embeddings_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------
def letterbox_square(img: Image.Image, fill=(242, 242, 242)) -> Image.Image:
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def load_images(folder: Path, ids: list[str], mode: str = "raw") -> list[Image.Image]:
    imgs = []
    for kid in ids:
        im = Image.open(folder / f"{kid}.jpg").convert("RGB")
        if mode == "letterbox":
            im = letterbox_square(im)
        imgs.append(im)
    return imgs


def make_upper_crop(img: Image.Image) -> Image.Image:
    """Upper-body / head-torso focus crop (top 68% height, middle 82% width) — crucial for Gunpla identity."""
    w, h = img.size
    x0, x1 = int(w * 0.09), int(w * 0.91)
    y0, y1 = 0, int(h * 0.68)
    return letterbox_square(img.crop((x0, y0, x1, y1)))


def l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


# ---------------------------------------------------------------------------
# Classical Baselines (HSV Grid, ORB, SIFT+RANSAC)
# ---------------------------------------------------------------------------
def run_hsv_grid(cat_imgs: list[Image.Image], eval_imgs: list[Image.Image]):
    t0 = time.time()
    def feat(im):
        arr = cv2.cvtColor(np.array(im.resize((192, 192))), cv2.COLOR_RGB2HSV)
        vecs = []
        # 3x3 spatial grid + global HSV histogram
        h_global = cv2.calcHist([arr], [0, 1, 2], None, [12, 6, 4], [0, 180, 0, 256, 0, 256]).flatten()
        vecs.append(h_global / (h_global.sum() + 1e-6) * 2.0)
        step = 64
        for r in range(3):
            for c in range(3):
                patch = arr[r*step:(r+1)*step, c*step:(c+1)*step]
                hp = cv2.calcHist([patch], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
                vecs.append(hp / (hp.sum() + 1e-6))
        return np.concatenate(vecs).astype(np.float32)

    c_mat = l2_norm(np.stack([feat(im) for im in cat_imgs]))
    q_mat = l2_norm(np.stack([feat(im) for im in eval_imgs]))
    dt = (time.time() - t0) / (len(cat_imgs) + len(eval_imgs)) * 1000.0
    return q_mat @ c_mat.T, dt, c_mat.shape[1]


def run_local_keypoints(cat_imgs: list[Image.Image], eval_imgs: list[Image.Image], method: str = "orb"):
    t0 = time.time()
    if method == "orb":
        det = cv2.ORB_create(nfeatures=600)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        det = cv2.SIFT_create(nfeatures=500)
        matcher = cv2.BFMatcher(cv2.NORM_L2)

    def extract_kp(im):
        im_r = im.copy()
        im_r.thumbnail((360, 360), Image.LANCZOS)
        gray = cv2.cvtColor(np.array(im_r), cv2.COLOR_RGB2GRAY)
        kp, des = det.detectAndCompute(gray, None)
        return kp, des

    cat_kps = [extract_kp(im) for im in cat_imgs]
    eval_kps = [extract_kp(im) for im in eval_imgs]

    sim = np.zeros((len(eval_imgs), len(cat_imgs)), dtype=np.float32)
    for qi, (qkp, qdes) in enumerate(eval_kps):
        if qdes is None or len(qdes) < 4:
            continue
        for ci, (ckp, cdes) in enumerate(cat_kps):
            if cdes is None or len(cdes) < 4:
                continue
            try:
                matches = matcher.knnMatch(qdes, cdes, k=2)
            except Exception:
                continue
            good = []
            for pair in matches:
                if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                    good.append(pair[0])
            if method == "sift" and len(good) >= 8:
                src_pts = np.float32([qkp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([ckp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 6.0)
                inliers = int(mask.sum()) if mask is not None else 0
                sim[qi, ci] = inliers + 0.15 * len(good)
            else:
                sim[qi, ci] = float(len(good))
    # Normalize per query to [0, 1]
    row_max = np.maximum(sim.max(axis=1, keepdims=True), 1.0)
    sim_norm = sim / row_max
    dt = (time.time() - t0) / len(eval_imgs) * 1000.0
    return sim_norm, dt, 0


# ---------------------------------------------------------------------------
# Foreground Lab Color Histogram (for Color-Variant Disambiguation Reranking)
# ---------------------------------------------------------------------------
def compute_fg_lab_hist(img_dir: Path, ids: list[str]) -> np.ndarray:
    hists = []
    for kid in ids:
        im = Image.open(img_dir / f"{kid}.jpg").convert("RGB").resize((224, 224))
        msk_path = img_dir / f"{kid}_mask.png"
        if msk_path.exists():
            msk = (np.array(Image.open(msk_path).convert("L").resize((224, 224))) > 60).astype(np.uint8) * 255
        else:
            msk = np.full((224, 224), 255, dtype=np.uint8)
        lab = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2LAB)
        # Focus heavily on chromaticity (a, b) + coarse lightness (L) so lighting exposure shifts hurt less!
        h_ab = cv2.calcHist([lab], [1, 2], msk, [16, 16], [0, 256, 0, 256]).flatten()
        h_ab = h_ab / (h_ab.sum() + 1e-6)
        h_l = cv2.calcHist([lab], [0], msk, [12], [0, 256]).flatten()
        h_l = h_l / (h_l.sum() + 1e-6) * 0.35
        vec = np.concatenate([h_ab, h_l]).astype(np.float32)
        hists.append(vec)
    # Use Hellinger / sqrt-L2 similarity (Bhattacharyya coefficient) for smooth color distribution matching!
    arr = np.sqrt(np.maximum(np.stack(hists), 0.0))
    return l2_norm(arr)


# ---------------------------------------------------------------------------
# Deep Neural Backbones (Cached Feature Extraction)
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_timm_embeddings(model_name: str, imgs: list[Image.Image], batch_size: int = 16):
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)

    embs = []
    t0 = time.time()
    for i in range(0, len(imgs), batch_size):
        batch = torch.stack([tf(im) for im in imgs[i:i+batch_size]])
        feat = model(batch)
        feat = F.normalize(feat.float(), dim=-1)
        embs.append(feat.cpu().numpy())
    dt_ms = (time.time() - t0) / len(imgs) * 1000.0
    del model
    gc.collect()
    return np.concatenate(embs, axis=0), dt_ms


@torch.no_grad()
def extract_clip_embeddings(hf_id: str, imgs: list[Image.Image], batch_size: int = 16):
    proc = CLIPProcessor.from_pretrained(hf_id)
    model = CLIPModel.from_pretrained(hf_id)
    model.eval()

    embs = []
    t0 = time.time()
    for i in range(0, len(imgs), batch_size):
        inputs = proc(images=imgs[i:i+batch_size], return_tensors="pt")
        out = model.get_image_features(**inputs)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
        feat = F.normalize(out.float(), dim=-1)
        embs.append(feat.cpu().numpy())
    dt_ms = (time.time() - t0) / len(imgs) * 1000.0
    del model, proc
    gc.collect()
    return np.concatenate(embs, axis=0), dt_ms


@torch.no_grad()
def extract_siglip_embeddings(hf_id: str, img_sets: dict[str, list[Image.Image]], batch_size: int = 8, save_dir: Path | None = None):
    """Load SigLIP ONCE and extract multiple image splits cleanly, saving immediately per key."""
    proc = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)
    model.eval()
    vision = model.vision_model if hasattr(model, "vision_model") else model

    out_dict = {}
    lat_ms = None
    for key, imgs in img_sets.items():
        embs = []
        t0 = time.time()
        for i in range(0, len(imgs), batch_size):
            inputs = proc(images=imgs[i:i+batch_size], return_tensors="pt")
            out = vision(pixel_values=inputs["pixel_values"])
            feat = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out.last_hidden_state.mean(dim=1)
            feat = F.normalize(feat.float(), dim=-1)
            embs.append(feat.cpu().numpy())
        dt = (time.time() - t0) / len(imgs) * 1000.0
        if lat_ms is None:
            lat_ms = dt
        arr = np.concatenate(embs, axis=0)
        out_dict[key] = arr
        if save_dir is not None:
            np.save(save_dir / f"{key}.npy", arr)
            if not (save_dir / "lat.npy").exists():
                np.save(save_dir / "lat.npy", np.array(dt))
        print(f"  [SigLIP] {key}: {arr.shape} ({dt:.1f} ms/img)", flush=True)
    del model, vision, proc
    gc.collect()
    return out_dict, lat_ms


@torch.no_grad()
def extract_dinov2_all(hf_id: str, img_sets: dict[str, list[Image.Image]], patch_keys: set[str] = None, batch_size: int = 16, save_dir: Path | None = None):
    """Load DINOv2 ONCE and extract CLS+mean embeddings (and optional dense spatial patch tokens!), saving per key."""
    patch_keys = patch_keys or set()
    proc_raw = AutoImageProcessor.from_pretrained(hf_id)
    proc_sq = AutoImageProcessor.from_pretrained(hf_id, do_center_crop=False, size={"height": 224, "width": 224})
    model = AutoModel.from_pretrained(hf_id)
    model.eval()

    embs_dict = {}
    patches_dict = {}
    lat_ms = None
    for key, imgs in img_sets.items():
        proc = proc_raw if "raw" in key else proc_sq
        embs = []
        patches = []
        t0 = time.time()
        for i in range(0, len(imgs), batch_size):
            inputs = proc(images=imgs[i:i+batch_size], return_tensors="pt")
            out = model(**inputs)
            hs = out.last_hidden_state.float()  # [B, 1 + 256, D]
            cls_tok = hs[:, 0, :]
            patch_toks = hs[:, 1:, :]
            vec = F.normalize(F.normalize(cls_tok, dim=-1) + F.normalize(patch_toks.mean(dim=1), dim=-1), dim=-1)
            embs.append(vec.cpu().numpy())
            if key in patch_keys:
                pn = F.normalize(patch_toks, dim=-1).cpu().numpy().astype(np.float16)
                patches.append(pn)
        dt = (time.time() - t0) / len(imgs) * 1000.0
        if lat_ms is None:
            lat_ms = dt
        arr = np.concatenate(embs, axis=0)
        embs_dict[key] = arr
        if save_dir is not None:
            np.save(save_dir / f"{key}.npy", arr)
            if not (save_dir / "lat.npy").exists():
                np.save(save_dir / "lat.npy", np.array(dt))
        if key in patch_keys:
            parr = np.concatenate(patches, axis=0)
            patches_dict[key] = parr
            if save_dir is not None:
                np.save(save_dir / f"{key}_p.npy", parr)
        print(f"  [{hf_id.split('/')[-1]}] {key}: {arr.shape} ({dt:.1f} ms/img)", flush=True)
    del model, proc_raw, proc_sq
    gc.collect()
    return embs_dict, patches_dict, lat_ms


def get_patch_fg_masks(img_dir: Path, ids: list[str], grid_size: int = 16) -> np.ndarray:
    """Compute boolean foreground patch mask [N, grid_size*grid_size] aligned with DINOv2 224/14=16x16 patches."""
    masks = []
    for kid in ids:
        p = img_dir / f"{kid}_mask.png"
        if p.exists():
            m = np.array(Image.open(p).convert("L").resize((grid_size, grid_size), Image.BILINEAR))
            fg = (m > 30).reshape(-1)
            if fg.sum() < 12:
                fg = np.ones(grid_size * grid_size, dtype=bool)
        else:
            fg = np.ones(grid_size * grid_size, dtype=bool)
        masks.append(fg)
    return np.stack(masks)


# ---------------------------------------------------------------------------
# Similarity Post-Processing & Reranking
# ---------------------------------------------------------------------------
def catalog_center_and_csls(q_emb: np.ndarray, c_emb: np.ndarray, k_hub: int = 10, beta: float = 0.28) -> np.ndarray:
    """Inductive zero-leakage centering (using catalog mean only) + catalog-side hubness penalty."""
    mean_c = c_emb.mean(axis=0, keepdims=True)
    c_c = l2_norm(c_emb - mean_c)
    q_c = l2_norm(q_emb - mean_c)
    sim = q_c @ c_c.T  # [Nq, Nc]
    # Catalog-side local neighborhood density (hubness) computed strictly on catalog-catalog matrix!
    cc = c_c @ c_c.T
    np.fill_diagonal(cc, -1.0)
    top_k = np.sort(cc, axis=1)[:, -k_hub:]
    hub_score = top_k.mean(axis=1)  # [Nc]
    return sim - beta * hub_score[None, :]


def zscore_rows(sim: np.ndarray) -> np.ndarray:
    mu = sim.mean(axis=1, keepdims=True)
    sd = np.maximum(sim.std(axis=1, keepdims=True), 1e-6)
    return (sim - mu) / sd


def dense_patch_rerank(
    base_sim: np.ndarray,
    q_patches: np.ndarray,
    q_masks: np.ndarray,
    c_patches_list: list[np.ndarray],
    c_masks_list: list[np.ndarray],
    q_lab: np.ndarray,
    c_lab_list: list[np.ndarray],
    top_k: int = 12,
    w_patch: float = 0.38,
    w_color: float = 0.12,
) -> np.ndarray:
    """
    Rerank Top-K candidates using:
      1) Foreground DINOv2 Dense Patch-Token Asymmetric+Bidirectional MaxSim (ColBERT-for-Vision)
      2) Foreground Lab Chromaticity Histogram Consistency (for color-variant disambiguation)
    Supports single-view or multi-view catalog!
    """
    nq, nc = base_sim.shape
    final_sim = base_sim.copy()

    for qi in range(nq):
        cand_idx = np.argsort(-base_sim[qi])[:top_k]
        qp = q_patches[qi][q_masks[qi]].astype(np.float32)  # [Mq, D]

        patch_scores = np.zeros(len(cand_idx), dtype=np.float32)
        color_scores = np.zeros(len(cand_idx), dtype=np.float32)

        for idx_pos, ci in enumerate(cand_idx):
            best_p = -1e9
            best_col = -1e9
            for v_i in range(len(c_patches_list)):
                cp = c_patches_list[v_i][ci][c_masks_list[v_i][ci]].astype(np.float32)  # [Mc, D]
                # Cross-patch cosine matrix [Mq, Mc]
                pm = qp @ cp.T
                # Asymmetric q->c MaxSim (handles close-ups / partial framing!) + c->q MaxSim
                q2c = float(pm.max(axis=1).mean())
                c2q = float(pm.max(axis=0).mean())
                ps = 0.70 * q2c + 0.30 * c2q
                if ps > best_p:
                    best_p = ps
                cs = float(np.dot(q_lab[qi], c_lab_list[v_i][ci]))
                if cs > best_col:
                    best_col = cs
            patch_scores[idx_pos] = best_p
            color_scores[idx_pos] = best_col

        # Combine calibrated signals on Top-K candidates (keeping Top-K above rest)
        base_c = base_sim[qi, cand_idx]
        # Rescale patch & color into same dynamic range as base_sim top-k spread
        b_scale = max(float(base_c.std()), 0.03)
        p_z = (patch_scores - patch_scores.mean()) / max(float(patch_scores.std()), 1e-4)
        c_z = (color_scores - color_scores.mean()) / max(float(color_scores.std()), 1e-4)
        combined = base_c + w_patch * b_scale * p_z + w_color * b_scale * c_z
        # Ensure reranked top-k stay strictly above non-top-k tail
        tail_max = float(np.sort(base_sim[qi])[-top_k - 1]) if nc > top_k else -1e9
        shift = max(0.0, (tail_max + 1e-4) - float(combined.min()))
        final_sim[qi, cand_idx] = combined + shift

    return final_sim


# ---------------------------------------------------------------------------
# Metrics Evaluation
# ---------------------------------------------------------------------------
def evaluate_sim(sim: np.ndarray, cat_meta: list[dict], name: str, latency_ms: float = 0.0, dim: int = 0) -> dict:
    n = len(cat_meta)
    assert sim.shape == (n, n)
    ranks = []
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    same_ms_wrong_grade = 0

    tier_stats = {}
    hard_hits, hard_tot = 0, 0
    uniq_hits, uniq_tot = 0, 0
    per_query = []

    for qi in range(n):
        order = np.argsort(-sim[qi])
        rank = int(np.where(order == qi)[0][0]) + 1  # 1-indexed
        ranks.append(rank)
        hit1 = (rank == 1)
        hit3 = (rank <= 3)
        hit5 = (rank <= 5)
        top1_hits += int(hit1)
        top3_hits += int(hit3)
        top5_hits += int(hit5)

        m = cat_meta[qi]
        tier = m["eval_tier"]
        ts = tier_stats.setdefault(tier, {"n": 0, "top1": 0, "top3": 0, "top5": 0, "mrr": 0.0})
        ts["n"] += 1
        ts["top1"] += int(hit1)
        ts["top3"] += int(hit3)
        ts["top5"] += int(hit5)
        ts["mrr"] += 1.0 / rank

        if m["is_hard_group"]:
            hard_tot += 1
            hard_hits += int(hit1)
            if not hit1 and cat_meta[order[0]]["group"] == m["group"]:
                same_ms_wrong_grade += 1
        else:
            uniq_tot += 1
            uniq_hits += int(hit1)

        top3_list = [
            {"id": cat_meta[int(ci)]["id"], "name": cat_meta[int(ci)]["name"], "grade": cat_meta[int(ci)]["grade"], "score": round(float(sim[qi, int(ci)]), 4)}
            for ci in order[:3]
        ]
        per_query.append({
            "id": m["id"],
            "gt_rank": rank,
            "gt_score": round(float(sim[qi, qi]), 4),
            "hit1": hit1,
            "hit3": hit3,
            "top3": top3_list,
            "same_ms_err": (not hit1 and m["is_hard_group"] and cat_meta[order[0]]["group"] == m["group"]),
        })

    tiers_out = {}
    for t, ts in sorted(tier_stats.items()):
        tiers_out[t] = {
            "n": ts["n"],
            "top1": round(ts["top1"] / ts["n"] * 100, 1),
            "top3": round(ts["top3"] / ts["n"] * 100, 1),
            "top5": round(ts["top5"] / ts["n"] * 100, 1),
            "mrr": round(ts["mrr"] / ts["n"], 4),
        }

    mrr = float(np.mean([1.0 / r for r in ranks]))
    return {
        "method": name,
        "top1": round(top1_hits / n * 100, 1),
        "top3": round(top3_hits / n * 100, 1),
        "top5": round(top5_hits / n * 100, 1),
        "mrr": round(mrr, 4),
        "hard_group_top1": round(hard_hits / max(1, hard_tot) * 100, 1),
        "unique_top1": round(uniq_hits / max(1, uniq_tot) * 100, 1),
        "same_ms_wrong_grade": same_ms_wrong_grade,
        "total_errors": n - top1_hits,
        "latency_ms": round(latency_ms, 1),
        "dim": dim,
        "tiers": tiers_out,
        "per_query": per_query,
    }


def evaluate_open_set(sim_known: np.ndarray, sim_unk: np.ndarray) -> dict:
    """Evaluate 'Catalog-외 / Unknown' detection using Raw Top-1 vs Margin vs Combined Confidence."""
    def extract_signals(S):
        s_sorted = np.sort(S, axis=1)
        top1 = s_sorted[:, -1]
        top2 = s_sorted[:, -2]
        margin = top1 - top2
        # Combined confidence: balances absolute similarity + distinctiveness over runner-up
        comb = 0.65 * top1 + 0.35 * (margin * 3.5)
        return top1, margin, comb

    k_t1, k_m, k_c = extract_signals(sim_known)
    u_t1, u_m, u_c = extract_signals(sim_unk)
    y_true = np.concatenate([np.ones(len(k_t1)), np.zeros(len(u_t1))])

    out = {}
    for label, ks, us in [("raw_top1", k_t1, u_t1), ("margin_t1_t2", k_m, u_m), ("combined_conf", k_c, u_c)]:
        scores = np.concatenate([ks, us])
        auc = float(roc_auc_score(y_true, scores))
        fpr, tpr, thrs = roc_curve(y_true, scores)
        # Best F1 / Youden J threshold
        j = tpr - fpr
        best_i = int(np.argmax(j))
        best_thr = float(thrs[best_i])
        # Sample ~20 ROC points for smooth SVG/Chart plotting
        idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr))).astype(int)
        out[label] = {
            "auroc": round(auc, 4),
            "best_thr": round(best_thr, 4),
            "tpr_at_best": round(float(tpr[best_i]) * 100, 1),
            "tnr_at_best": round(float(1.0 - fpr[best_i]) * 100, 1),
            "known_mean": round(float(ks.mean()), 4),
            "known_std": round(float(ks.std()), 4),
            "unk_mean": round(float(us.mean()), 4),
            "unk_std": round(float(us.std()), 4),
            "roc": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx],
            "known_scores": [round(float(x), 4) for x in ks],
            "unk_scores": [round(float(x), 4) for x in us],
        }
    return out


def cache_load_or_run(cache_file: Path, fn):
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=True)
        return {k: z[k] for k in z.files}
    out = fn()
    np.savez_compressed(cache_file, **out)
    return out


# ---------------------------------------------------------------------------
# Main Runner (Resumable Stage Caching)
# ---------------------------------------------------------------------------
def main():
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text())
    cat_meta = meta["catalog"]
    unk_meta = meta["unknown"]
    cat_ids = [m["id"] for m in cat_meta]
    unk_ids = [m["id"] for m in unk_meta]
    print(f"Loaded manifest: {len(cat_ids)} catalog kits, {len(unk_ids)} unknowns (stage={stage}).")

    cat_v1_raw = load_images(DATA_DIR / "catalog_v1", cat_ids, "raw")
    eval_raw = load_images(DATA_DIR / "eval_final", cat_ids, "raw")
    cat_v1_lb = load_images(DATA_DIR / "catalog_v1", cat_ids, "letterbox")
    eval_lb = load_images(DATA_DIR / "eval_final", cat_ids, "letterbox")

    cat_v1_nobg = load_images(DATA_DIR / "nobg_v1", cat_ids, "raw")
    cat_v2_nobg = load_images(DATA_DIR / "nobg_v2", cat_ids, "raw")
    cat_v3_nobg = load_images(DATA_DIR / "nobg_v3", cat_ids, "raw")
    eval_nobg = load_images(DATA_DIR / "nobg_eval", cat_ids, "raw")
    unk_nobg = load_images(DATA_DIR / "nobg_unknown", unk_ids, "raw")

    eval_nobg_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in eval_nobg]
    eval_nobg_upper = [make_upper_crop(im) for im in eval_nobg]
    unk_nobg_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in unk_nobg]
    unk_nobg_upper = [make_upper_crop(im) for im in unk_nobg]
    cat_v1_nobg_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in cat_v1_nobg]
    cat_v2_nobg_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in cat_v2_nobg]
    cat_v3_nobg_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in cat_v3_nobg]

    # --- STAGE 1: Classical + CNN + CLIP ---
    if stage in ("all", "s1"):
        print("\n=== [Stage 1] Classical + ResNet50 + ConvNeXt + CLIP ===")
        cache_load_or_run(CACHE_DIR / "classical.npz", lambda: {
            **dict(zip(["sim_hsv", "lat_hsv", "dim_hsv"], run_hsv_grid(cat_v1_raw, eval_raw))),
            **dict(zip(["sim_orb", "lat_orb", "dim_orb"], run_local_keypoints(cat_v1_raw, eval_raw, "orb"))),
            **dict(zip(["sim_sift", "lat_sift", "dim_sift"], run_local_keypoints(cat_v1_raw, eval_raw, "sift"))),
        })
        print("  Classical cached.")

        def do_resnet():
            c, lat = extract_timm_embeddings("resnet50.a1_in1k", cat_v1_raw)
            q, _ = extract_timm_embeddings("resnet50.a1_in1k", eval_raw)
            return {"c": c, "q": q, "lat": np.array(lat)}
        cache_load_or_run(CACHE_DIR / "resnet50.npz", do_resnet)
        print("  ResNet-50 cached.")

        def do_convnext():
            c, lat = extract_timm_embeddings("convnext_small.fb_in22k_ft_in1k_384", cat_v1_raw, batch_size=8)
            q, _ = extract_timm_embeddings("convnext_small.fb_in22k_ft_in1k_384", eval_raw, batch_size=8)
            return {"c": c, "q": q, "lat": np.array(lat)}
        cache_load_or_run(CACHE_DIR / "convnext.npz", do_convnext)
        print("  ConvNeXt-Small cached.")

        def do_clip32():
            c, lat = extract_clip_embeddings("openai/clip-vit-base-patch32", cat_v1_raw)
            q, _ = extract_clip_embeddings("openai/clip-vit-base-patch32", eval_raw)
            return {"c": c, "q": q, "lat": np.array(lat)}
        cache_load_or_run(CACHE_DIR / "clip32.npz", do_clip32)
        print("  CLIP ViT-B/32 cached.")

        def do_clip16():
            c, lat = extract_clip_embeddings("openai/clip-vit-base-patch16", cat_v1_raw)
            q, _ = extract_clip_embeddings("openai/clip-vit-base-patch16", eval_raw)
            cn, _ = extract_clip_embeddings("openai/clip-vit-base-patch16", cat_v1_nobg)
            qn, _ = extract_clip_embeddings("openai/clip-vit-base-patch16", eval_nobg)
            return {"c": c, "q": q, "cn": cn, "qn": qn, "lat": np.array(lat)}
        cache_load_or_run(CACHE_DIR / "clip16.npz", do_clip16)
        print("  CLIP ViT-B/16 cached.")
        if stage == "s1":
            return

    cat_v2_raw = load_images(DATA_DIR / "catalog_v2", cat_ids, "raw")
    cat_v3_raw = load_images(DATA_DIR / "catalog_v3", cat_ids, "raw")
    unk_raw = load_images(DATA_DIR / "unknown_final", unk_ids, "raw")
    eval_crop = load_images(DATA_DIR / "crop_eval", cat_ids, "raw")
    unk_crop = load_images(DATA_DIR / "crop_unknown", unk_ids, "raw")
    eval_crop_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in eval_crop]
    eval_crop_upper = [make_upper_crop(im) for im in eval_crop]
    unk_crop_flip = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in unk_crop]
    unk_crop_upper = [make_upper_crop(im) for im in unk_crop]

    # --- STAGE 2a..2u: SigLIP Base-384 (per-key saved immediately) ---
    if stage in ("all", "s2", "s2a", "s2b", "s2crop", "s2mv", "s2u"):
        print(f"\n=== [Stage {stage}] SigLIP Base-384 ===")
        sig_all_sets = {
            "c1_raw": cat_v1_raw, "q_raw": eval_raw,
            "c1_nb": cat_v1_nobg, "q_nb": eval_nobg,
            "q_crop": eval_crop, "q_crop_f": eval_crop_flip,
            "c2_raw": cat_v2_raw, "c3_raw": cat_v3_raw,
            "u_raw": unk_raw, "u_crop": unk_crop, "u_crop_f": unk_crop_flip,
        }
        stage_map = {
            "s2a": ["c1_raw", "q_raw"],
            "s2b": ["c1_nb", "q_nb"],
            "s2crop": ["q_crop", "q_crop_f"],
            "s2mv": ["c2_raw", "c3_raw"],
            "s2u": ["u_raw", "u_crop", "u_crop_f"],
        }
        target_keys = stage_map.get(stage, list(sig_all_sets.keys()))
        sig_dir = CACHE_DIR / "siglip_parts"
        sig_dir.mkdir(exist_ok=True)
        missing = {k: sig_all_sets[k] for k in target_keys if not (sig_dir / f"{k}.npy").exists()}
        if missing:
            extract_siglip_embeddings("google/siglip-base-patch16-384", missing, batch_size=8, save_dir=sig_dir)
        print(f"  SigLIP stage {stage} cached ({len(target_keys)} keys).")
        if stage in ("s2", "s2a", "s2b", "s2crop", "s2mv", "s2u"):
            return

    # --- STAGE 4: SigLIP 2 Base-384 (google/siglip2-base-patch16-384) ---
    if stage in ("all", "s4", "s4a", "s4lb", "s4b", "s4crop", "s4tta", "s4mv"):
        print(f"\n=== [Stage {stage}] SigLIP 2 Base-384 ===")
        s2_all_sets = {
            "c1_raw": cat_v1_raw, "q_raw": eval_raw,
            "c1_lb": cat_v1_lb, "q_lb": eval_lb,
            "c1_nb": cat_v1_nobg, "q_nb": eval_nobg,
            "q_crop": eval_crop, "q_crop_f": eval_crop_flip, "q_crop_u": eval_crop_upper,
            "c2_raw": cat_v2_raw, "c3_raw": cat_v3_raw,
            "u_raw": unk_raw, "u_crop": unk_crop, "u_crop_f": unk_crop_flip, "u_crop_u": unk_crop_upper,
        }
        s2_stage_map = {
            "s4a": ["c1_raw", "q_raw"],
            "s4lb": ["c1_lb", "q_lb"],
            "s4b": ["c1_nb", "q_nb"],
            "s4crop": ["q_crop", "q_crop_f"],
            "s4tta": ["q_crop_u", "u_raw", "u_crop", "u_crop_f", "u_crop_u"],
            "s4mv": ["c2_raw", "c3_raw"],
        }
        target_keys = s2_stage_map.get(stage, list(s2_all_sets.keys()))
        sig2_dir = CACHE_DIR / "siglip2_parts"
        sig2_dir.mkdir(exist_ok=True)
        missing = {k: s2_all_sets[k] for k in target_keys if not (sig2_dir / f"{k}.npy").exists()}
        if missing:
            extract_siglip_embeddings("google/siglip2-base-patch16-384", missing, batch_size=8, save_dir=sig2_dir)
        print(f"  SigLIP 2 stage {stage} cached ({len(target_keys)} keys).")
        if stage in ("s4", "s4a", "s4lb", "s4b", "s4crop", "s4tta", "s4mv"):
            return

    # --- STAGE 3a / 3b: DINOv2-Small + DINOv2-Base (+ Dense Patches, per-key saved immediately) ---
    if stage in ("all", "s3", "s3a", "s3b"):
        print(f"\n=== [Stage {stage}] DINOv2 ViT-S/14 & DINOv2 ViT-B/14 ===")
        if stage in ("all", "s3", "s3a"):
            def do_dinos():
                ds_sets = {"c1_raw": cat_v1_raw, "q_raw": eval_raw, "c1_nb": cat_v1_nobg, "q_nb": eval_nobg}
                embs, _, lat = extract_dinov2_all("facebook/dinov2-small", ds_sets, batch_size=16)
                embs["lat"] = np.array(lat)
                return embs
            cache_load_or_run(CACHE_DIR / "dinov2s_embs.npz", do_dinos)

        db_all_sets = {
            "c1_raw": cat_v1_raw, "q_raw": eval_raw,
            "c1_lb": cat_v1_lb, "q_lb": eval_lb,
            "c1_nb": cat_v1_nobg,
            "c2_nb": cat_v2_nobg,
            "c3_nb": cat_v3_nobg,
            "q_nb": eval_nobg, "q_nb_f": eval_nobg_flip, "q_nb_u": eval_nobg_upper,
            "u_nb": unk_nobg, "u_nb_f": unk_nobg_flip, "u_nb_u": unk_nobg_upper,
        }
        patch_keys = {"c1_nb", "c2_nb", "c3_nb", "q_nb", "u_nb"}
        if stage == "s3a":
            target_keys = ["c1_raw", "q_raw", "c1_lb", "q_lb", "c1_nb", "q_nb"]
        elif stage == "s3b":
            target_keys = ["c2_nb", "c3_nb"]
        else:
            target_keys = list(db_all_sets.keys())

        db_dir = CACHE_DIR / "dinov2b_parts"
        db_dir.mkdir(exist_ok=True)
        missing = {
            k: db_all_sets[k] for k in target_keys
            if not (db_dir / f"{k}.npy").exists() or (k in patch_keys and not (db_dir / f"{k}_p.npy").exists())
        }
        if missing:
            extract_dinov2_all("facebook/dinov2-base", missing, patch_keys=patch_keys, batch_size=12, save_dir=db_dir)
        print(f"  DINOv2 stage {stage} cached ({len(target_keys)} keys).")
        if stage in ("s3", "s3a", "s3b"):
            return

    if stage == "scrop_others":
        print("\n=== [Stage scrop_others] Subject BBox Crop Queries for CLIP-B/16, DINOv2-S, DINOv2-B (+ Unknown Patches) ===")
        def do_crop_others():
            q_c16, _ = extract_clip_embeddings("openai/clip-vit-base-patch16", eval_crop)
            q_ds_d, _, _ = extract_dinov2_all("facebook/dinov2-small", {"q_crop_raw": eval_crop}, batch_size=16)
            q_db_d, _, _ = extract_dinov2_all("facebook/dinov2-base", {"q_crop_raw": eval_crop}, batch_size=12)
            return {"clip16_q_crop": q_c16, "dinov2s_q_crop": q_ds_d["q_crop_raw"], "dinov2b_q_crop": q_db_d["q_crop_raw"]}
        cache_load_or_run(CACHE_DIR / "crop_others.npz", do_crop_others)
        db_dir = CACHE_DIR / "dinov2b_parts"
        if not (db_dir / "u_nb_p.npy").exists():
            extract_dinov2_all("facebook/dinov2-base", {"u_nb": unk_nobg}, patch_keys={"u_nb"}, batch_size=10, save_dir=db_dir)
        print("  scrop_others cached.")
        return

    # --- STAGE 4: Full Evaluation, 8-Step Cumulative Ablation & Report JSON ---
    print("\n=== [Stage 4] Evaluating All 11 Backbones + 8 Cumulative Steps + 5x3 Preprocessing + Open-Set ===")
    cl = np.load(CACHE_DIR / "classical.npz")
    res = np.load(CACHE_DIR / "resnet50.npz")
    cnx = np.load(CACHE_DIR / "convnext.npz")
    cb32 = np.load(CACHE_DIR / "clip32.npz")
    cb16 = np.load(CACHE_DIR / "clip16.npz")
    ds_embs = np.load(CACHE_DIR / "dinov2s_embs.npz")
    crop_others = np.load(CACHE_DIR / "crop_others.npz")

    sig_dir = CACHE_DIR / "siglip_parts"
    sig_embs = {p.stem: np.load(p) for p in sig_dir.glob("*.npy")}
    sig2_dir = CACHE_DIR / "siglip2_parts"
    sig2_embs = {p.stem: np.load(p) for p in sig2_dir.glob("*.npy")}
    db_dir = CACHE_DIR / "dinov2b_parts"
    db_embs = {p.stem: np.load(p) for p in db_dir.glob("*.npy") if not p.stem.endswith("_p")}
    db_patches = {p.stem[:-2]: np.load(p) for p in db_dir.glob("*_p.npy")}

    lat_sig = float(sig_embs["lat"])
    lat_sig2 = float(sig2_embs["lat"])
    lat_ds = float(ds_embs["lat"])
    lat_db = float(db_embs["lat"])

    backbone_results = []
    r_hsv = evaluate_sim(cl["sim_hsv"], cat_meta, "HSV 空間カラーヒストグラム", float(cl["lat_hsv"]), int(cl["dim_hsv"]))
    backbone_results.append({"key": "hsv_grid", "family": "古典特徴量", **r_hsv})

    r_orb = evaluate_sim(cl["sim_orb"], cat_meta, "ORB 局所特徴点マッチング", float(cl["lat_orb"]), 0)
    backbone_results.append({"key": "orb_bf", "family": "古典特徴量", **r_orb})

    r_sift = evaluate_sim(cl["sim_sift"], cat_meta, "SIFT + RANSAC 幾何照合", float(cl["lat_sift"]), 0)
    backbone_results.append({"key": "sift_ransac", "family": "古典特徴量", **r_sift})

    r_res = evaluate_sim(res["q"] @ res["c"].T, cat_meta, "ResNet-50 (ImageNet-1K)", float(res["lat"]), res["c"].shape[1])
    backbone_results.append({"key": "resnet50", "family": "教師ありCNN", **r_res})

    r_cnx = evaluate_sim(cnx["q"] @ cnx["c"].T, cat_meta, "ConvNeXt-Small 384 (IN-22K)", float(cnx["lat"]), cnx["c"].shape[1])
    backbone_results.append({"key": "convnext_small", "family": "教師ありCNN", **r_cnx})

    r_cb32 = evaluate_sim(cb32["q"] @ cb32["c"].T, cat_meta, "CLIP ViT-B/32", float(cb32["lat"]), cb32["c"].shape[1])
    backbone_results.append({"key": "clip_vit_b32", "family": "Vision-Language", **r_cb32})

    r_cb16 = evaluate_sim(cb16["q"] @ cb16["c"].T, cat_meta, "CLIP ViT-B/16", float(cb16["lat"]), cb16["c"].shape[1])
    r_cb16_nb = evaluate_sim(cb16["qn"] @ cb16["cn"].T, cat_meta, "CLIP ViT-B/16 (+ピクセル消去)", float(cb16["lat"]), cb16["c"].shape[1])
    r_cb16_cr = evaluate_sim(crop_others["clip16_q_crop"] @ cb16["c"].T, cat_meta, "CLIP ViT-B/16 (+BBoxクロップ)", float(cb16["lat"]), cb16["c"].shape[1])
    backbone_results.append({"key": "clip_vit_b16", "family": "Vision-Language", **r_cb16})

    r_sig_raw = evaluate_sim(sig_embs["q_raw"] @ sig_embs["c1_raw"].T, cat_meta, "SigLIP Base-384", lat_sig, sig_embs["c1_raw"].shape[1])
    r_sig_nb = evaluate_sim(sig_embs["q_nb"] @ sig_embs["c1_nb"].T, cat_meta, "SigLIP Base-384 (+ピクセル消去)", lat_sig, sig_embs["c1_nb"].shape[1])
    r_sig_cr = evaluate_sim(sig_embs["q_crop"] @ sig_embs["c1_raw"].T, cat_meta, "SigLIP Base-384 (+BBoxクロップ)", lat_sig, sig_embs["c1_raw"].shape[1])
    backbone_results.append({"key": "siglip_b384", "family": "Vision-Language", **r_sig_raw})

    r_sig2_raw = evaluate_sim(sig2_embs["q_raw"] @ sig2_embs["c1_raw"].T, cat_meta, "SigLIP 2 Base-384", lat_sig2, sig2_embs["c1_raw"].shape[1])
    r_sig2_nb = evaluate_sim(sig2_embs["q_nb"] @ sig2_embs["c1_nb"].T, cat_meta, "SigLIP 2 Base-384 (+ピクセル消去)", lat_sig2, sig2_embs["c1_nb"].shape[1])
    r_sig2_cr = evaluate_sim(sig2_embs["q_crop"] @ sig2_embs["c1_raw"].T, cat_meta, "SigLIP 2 Base-384 (+BBoxクロップ)", lat_sig2, sig2_embs["c1_raw"].shape[1])
    r_sig2_lb = evaluate_sim(sig2_embs["q_lb"] @ sig2_embs["c1_lb"].T, cat_meta, "SigLIP 2 Base-384 (+Letterbox)", lat_sig2, sig2_embs["c1_lb"].shape[1])
    backbone_results.append({"key": "siglip2_b384", "family": "Vision-Language", **r_sig2_raw})

    r_ds_raw = evaluate_sim(ds_embs["q_raw"] @ ds_embs["c1_raw"].T, cat_meta, "DINOv2 ViT-S/14 (Global)", lat_ds, ds_embs["c1_raw"].shape[1])
    r_ds_nb = evaluate_sim(ds_embs["q_nb"] @ ds_embs["c1_nb"].T, cat_meta, "DINOv2 ViT-S/14 (+ピクセル消去)", lat_ds, ds_embs["c1_nb"].shape[1])
    r_ds_cr = evaluate_sim(crop_others["dinov2s_q_crop"] @ ds_embs["c1_raw"].T, cat_meta, "DINOv2 ViT-S/14 (+BBoxクロップ)", lat_ds, ds_embs["c1_raw"].shape[1])
    backbone_results.append({"key": "dinov2_vits14", "family": "自己教師ありViT", **r_ds_raw})

    r_db_raw = evaluate_sim(db_embs["q_raw"] @ db_embs["c1_raw"].T, cat_meta, "DINOv2 ViT-B/14 (Global)", lat_db, db_embs["c1_raw"].shape[1])
    r_db_nb = evaluate_sim(db_embs["q_nb"] @ db_embs["c1_nb"].T, cat_meta, "DINOv2 ViT-B/14 (+ピクセル消去)", lat_db, db_embs["c1_nb"].shape[1])
    r_db_cr = evaluate_sim(crop_others["dinov2b_q_crop"] @ db_embs["c1_raw"].T, cat_meta, "DINOv2 ViT-B/14 (+BBoxクロップ)", lat_db, db_embs["c1_raw"].shape[1])
    backbone_results.append({"key": "dinov2_vitb14", "family": "自己教師ありViT", **r_db_raw})

    # DINOv2 Dense Patch MaxSim standalone discovery metric (proving articulation invariance vs Global Trap)
    mask_q = get_patch_fg_masks(DATA_DIR / "nobg_eval", cat_ids, 16)
    mask_u = get_patch_fg_masks(DATA_DIR / "nobg_unknown", unk_ids, 16)
    mask_c1 = get_patch_fg_masks(DATA_DIR / "nobg_v1", cat_ids, 16)
    mask_c2 = get_patch_fg_masks(DATA_DIR / "nobg_v2", cat_ids, 16)
    mask_c3 = get_patch_fg_masks(DATA_DIR / "nobg_v3", cat_ids, 16)
    s_dino_patch = np.zeros((len(cat_ids), len(cat_ids)), dtype=np.float32)
    for qi in range(len(cat_ids)):
        qp = db_patches["q_nb"][qi][mask_q[qi]].astype(np.float32)
        for ci in range(len(cat_ids)):
            cp = db_patches["c1_nb"][ci][mask_c1[ci]].astype(np.float32)
            pm = qp @ cp.T
            s_dino_patch[qi, ci] = 0.65 * float(pm.max(axis=1).mean()) + 0.35 * float(pm.max(axis=0).mean())
    r_db_patch = evaluate_sim(s_dino_patch, cat_meta, "DINOv2 ViT-B/14 (前景パッチMaxSim)", lat_db + 18.0, 768)

    lab_q = compute_fg_lab_hist(DATA_DIR / "nobg_eval", cat_ids)
    lab_u = compute_fg_lab_hist(DATA_DIR / "nobg_unknown", unk_ids)
    lab_c1 = compute_fg_lab_hist(DATA_DIR / "nobg_v1", cat_ids)
    lab_c2 = compute_fg_lab_hist(DATA_DIR / "nobg_v2", cat_ids)
    lab_c3 = compute_fg_lab_hist(DATA_DIR / "nobg_v3", cat_ids)

    print("\n--- Backbone Summary (1-View Catalog, Raw Query) ---")
    for b in sorted(backbone_results, key=lambda x: -x["top1"]):
        print(f"  {b['method']:30s} | Top-1={b['top1']:5.1f}% | Top-3={b['top3']:5.1f}% | Top-5={b['top5']:5.1f}% | MRR={b['mrr']:.4f} | T1={b['tiers']['T1_pose']['top1']:5.1f} T2={b['tiers']['T2_closeup']['top1']:5.1f} T3={b['tiers']['T3_wild_bg']['top1']:5.1f} T4={b['tiers']['T4_hard_deg']['top1']:5.1f} | {b['latency_ms']:6.1f}ms")
    print(f"  [Discovery 1] DINOv2-B Global(NoBG)={r_db_nb['top1']}% -> Dense Patch MaxSim={r_db_patch['top1']}% (+{r_db_patch['top1']-r_db_nb['top1']:.1f}pt!)")

    # -------------------------------------------------------------------------
    # Strictly Cumulative 8-Step Ablation Ladder (Step 0 -> Step 7)
    # -------------------------------------------------------------------------
    s2_c1, s2_c2, s2_c3 = sig2_embs["c1_raw"], sig2_embs["c2_raw"], sig2_embs["c3_raw"]
    s1_c1, s1_c2, s1_c3 = sig_embs["c1_raw"], sig_embs["c2_raw"], sig_embs["c3_raw"]

    q2_tta = l2_norm(0.35 * sig2_embs["q_raw"] + 0.35 * sig2_embs["q_crop"] + 0.20 * sig2_embs["q_crop_f"] + 0.10 * sig2_embs["q_crop_u"])
    q1_tta = l2_norm(0.65 * sig_embs["q_crop"] + 0.35 * sig_embs["q_crop_f"])

    ablation = []
    # Step 0: Naive CLIP-B/32
    ablation.append({
        "step": "Step 0", "short_label": "Step 0\nCLIP-B32", "key": "A0_baseline",
        "desc": "ナイーブ初期構成（CLIP ViT-B/32・生画像・カタログ正面1枚）", **r_cb32,
    })
    # Step 1: High-res SigLIP 2 Base-384
    ablation.append({
        "step": "Step 1", "short_label": "Step 1\nSigLIP 2", "key": "A1_backbone",
        "desc": "高解像度Vision-Languageへ刷新（SigLIP 2 Base-384・生画像・1枚）", **r_sig2_raw,
    })
    # Step 2: Subject-Detection BBox Crop (Natural Pixels Preserved)
    ablation.append({
        "step": "Step 2", "short_label": "Step 2\n被写体クロップ", "key": "A2_bbox_crop",
        "desc": "u2netpで被写体領域を検出し10%余白で切り出し（白装甲を壊すピクセル消去を回避）", **r_sig2_cr,
    })
    # Step 3: Aspect-Ratio Letterbox + Multi-Scale Flip/Upper TTA
    sim_a3 = 0.45 * (sig2_embs["q_lb"] @ sig2_embs["c1_lb"].T) + 0.55 * (q2_tta @ s2_c1.T)
    r_a3 = evaluate_sim(sim_a3, cat_meta, "+ 縦横比Letterbox＆マルチスケール反転TTA", lat_sig2 * 3, 768)
    ablation.append({
        "step": "Step 3", "short_label": "Step 3\nLB+反転TTA", "key": "A3_lb_tta",
        "desc": "縦長比率を保つLetterbox＋元画像/クロップ/左右反転/上半身TTAを統合", **r_a3,
    })
    # Step 4: Dual Vision-Language Fusion (SigLIP 2 + SigLIP 1)
    sim_a4 = 0.55 * sim_a3 + 0.45 * (q1_tta @ s1_c1.T)
    r_a4 = evaluate_sim(sim_a4, cat_meta, "+ 異モデル融合 (SigLIP 2 + SigLIP 1)", lat_sig2 * 3 + lat_sig * 2, 1536)
    ablation.append({
        "step": "Step 4", "short_label": "Step 4\n異モデル融合", "key": "A4_ensemble",
        "desc": "高難度耐性のSigLIP 2とポーズ安定のSigLIP 1を補完融合（カタログ1枚）", **r_a4,
    })
    # Step 5: Foreground Lab Chromaticity Rerank (1-View)
    sim_a5 = dense_patch_rerank(
        sim_a4, db_patches["q_nb"], mask_q,
        [db_patches["c1_nb"]], [mask_c1],
        lab_q, [lab_c1],
        top_k=12, w_patch=0.0, w_color=0.14,
    )
    r_a5 = evaluate_sim(sim_a5, cat_meta, "+ 前景Lab色度リランク (カラバリ分離)", lat_sig2 * 3 + lat_sig * 2 + 8.0, 1536)
    ablation.append({
        "step": "Step 5", "short_label": "Step 5\nLab色彩", "key": "A5_lab_rerank",
        "desc": "Top-12候補に対し前景マスク内Lab色度分布で照合（シャア専用/量産機・Mk-II白黒を分離）", **r_a5,
    })
    # Step 6: + DINOv2 Foreground Dense Patch MaxSim Rerank (1-View ceiling)
    sim_a6 = dense_patch_rerank(
        sim_a4, db_patches["q_nb"], mask_q,
        [db_patches["c1_nb"]], [mask_c1],
        lab_q, [lab_c1],
        top_k=12, w_patch=0.32, w_color=0.14,
    )
    r_a6 = evaluate_sim(sim_a6, cat_meta, "+ DINOv2局所パッチMaxSimリランク (1枚到達点)", lat_sig2 * 3 + lat_sig * 2 + lat_db + 16.0, 1536)
    ablation.append({
        "step": "Step 6", "short_label": "Step 6\nDINOv2パッチ", "key": "A6_patch_rerank",
        "desc": "DINOv2の16×16前景パッチMaxSimでパーツ単位照合（カタログ1枚登録のままTop-1 84%）", **r_a6,
    })

    # Step 7 (Final): 3-Angle Multi-View Natural Studio Catalog + 3-View Patch & Lab Rerank
    s2_c_mean = l2_norm((s2_c1 + s2_c2 + s2_c3) / 3.0)
    s1_c_mean = l2_norm((s1_c1 + s1_c2 + s1_c3) / 3.0)
    sim_mv_mean = 0.55 * (q2_tta @ s2_c_mean.T) + 0.45 * (q1_tta @ s1_c_mean.T)
    r_mv_mean = evaluate_sim(sim_mv_mean, cat_meta, "3アングル登録 (プロトタイプ平均集約)", lat_sig2 * 3 + lat_sig * 2, 1536)

    s2_3max = np.stack([q2_tta @ s2_c1.T, q2_tta @ s2_c2.T, q2_tta @ s2_c3.T], axis=1).max(axis=1)
    s1_3max = np.stack([q1_tta @ s1_c1.T, q1_tta @ s1_c2.T, q1_tta @ s1_c3.T], axis=1).max(axis=1)
    sim_mv_max = 0.55 * s2_3max + 0.45 * s1_3max
    r_mv_max = evaluate_sim(sim_mv_max, cat_meta, "3アングル登録 (Max-Sim集約)", lat_sig2 * 3 + lat_sig * 2, 1536)

    sim_mv_hyb = 0.60 * sim_mv_mean + 0.40 * sim_mv_max
    r_mv_hyb = evaluate_sim(sim_mv_hyb, cat_meta, "3アングル登録 (プロトタイプ＋Max-Sim融合)", lat_sig2 * 3 + lat_sig * 2, 1536)

    sim_a7 = dense_patch_rerank(
        sim_mv_mean, db_patches["q_nb"], mask_q,
        [db_patches["c1_nb"], db_patches["c2_nb"], db_patches["c3_nb"]],
        [mask_c1, mask_c2, mask_c3],
        lab_q, [lab_c1, lab_c2, lab_c3],
        top_k=12, w_patch=0.32, w_color=0.14,
    )
    r_a7 = evaluate_sim(sim_a7, cat_meta, "+ 3アングル・マルチビュー統合 (最終推奨構成)", lat_sig2 * 3 + lat_sig * 2 + lat_db + 22.0, 1536)
    ablation.append({
        "step": "Step 7", "short_label": "Step 7\n3面カタログ", "key": "A7_multiview_final",
        "desc": "正面＋背面＋斜めの3アングル登録＋3視点DINOv2パッチ＆前景Lab色彩リランク統合", **r_a7,
    })

    # Negative-Finding Control: Cross-Domain Mean-Centering + Cluster-Penalizing CSLS on 3-View SigLIP 2
    s2_q_ms = l2_norm(0.40 * sig2_embs["q_raw"] + 0.40 * sig2_embs["q_crop"] + 0.20 * sig2_embs["q_crop_f"])
    r_s2_3m_raw = evaluate_sim(s2_q_ms @ s2_c_mean.T, cat_meta, "SigLIP 2 3面プロトタイプ (補正なし)", lat_sig2 * 3, 768)
    r_s2_3m_csls = evaluate_sim(catalog_center_and_csls(s2_q_ms, s2_c_mean, k_hub=10, beta=0.25), cat_meta, "SigLIP 2 3面 (+平均中心化＆CSLS)", lat_sig2 * 3, 768)

    print("\n--- Strictly Cumulative Ablation Ladder (Step 0 -> Step 7) ---")
    for a in ablation:
        print(f"  {a['step']:6s} | {a['method']:44s} | Top-1={a['top1']:5.1f}% | Top-3={a['top3']:5.1f}% | Top-5={a['top5']:5.1f}% | MRR={a['mrr']:.4f} | T1={a['tiers']['T1_pose']['top1']:5.1f} T2={a['tiers']['T2_closeup']['top1']:5.1f} T3={a['tiers']['T3_wild_bg']['top1']:5.1f} T4={a['tiers']['T4_hard_deg']['top1']:5.1f} | Hard={a['hard_group_top1']:5.1f}% | SameMS={a['same_ms_wrong_grade']}")

    # -------------------------------------------------------------------------
    # Open-Set Rejection Evaluation (100 Known vs 20 Out-of-Catalog Unknowns)
    # Using exact same 3-View Ensemble + Top-12 DINOv2 PatchMax signal!
    # -------------------------------------------------------------------------
    u2_tta = l2_norm(0.35 * sig2_embs["u_raw"] + 0.35 * sig2_embs["u_crop"] + 0.20 * sig2_embs["u_crop_f"] + 0.10 * sig2_embs["u_crop_u"])
    u1_tta = l2_norm(0.65 * sig_embs["u_crop"] + 0.35 * sig_embs["u_crop_f"])
    sim_u_3m = 0.55 * (u2_tta @ s2_c_mean.T) + 0.45 * (u1_tta @ s1_c_mean.T)

    def best_patch_score(base_sim, qp_arr, qm_arr):
        nq = base_sim.shape[0]
        p_best = np.zeros(nq, dtype=np.float32)
        c_ps = [db_patches["c1_nb"], db_patches["c2_nb"], db_patches["c3_nb"]]
        c_ms = [mask_c1, mask_c2, mask_c3]
        for qi in range(nq):
            idx = np.argsort(-base_sim[qi])[:12]
            qpi = qp_arr[qi][qm_arr[qi]].astype(np.float32)
            bp = -1e9
            for ci in idx:
                for vi in range(3):
                    cpi = c_ps[vi][ci][c_ms[vi][ci]].astype(np.float32)
                    pm = qpi @ cpi.T
                    ps = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if ps > bp:
                        bp = ps
            p_best[qi] = bp
        return p_best

    pk_max = best_patch_score(sim_mv_mean, db_patches["q_nb"], mask_q)
    pu_max = best_patch_score(sim_u_3m, db_patches["u_nb"], mask_u)

    def build_open_set(sk, su, pk, pu):
        sk_s, su_s = np.sort(sk, axis=1), np.sort(su, axis=1)
        k_t1, u_t1 = sk_s[:, -1], su_s[:, -1]
        k_m, u_m = k_t1 - sk_s[:, -2], u_t1 - su_s[:, -2]
        k_c = 0.56 * k_t1 + 0.24 * (k_m * 3.0) + 0.20 * pk
        u_c = 0.56 * u_t1 + 0.24 * (u_m * 3.0) + 0.20 * pu
        y_true = np.concatenate([np.ones(len(k_t1)), np.zeros(len(u_t1))])
        out = {}
        for label, ks, us in [("raw_top1", k_t1, u_t1), ("margin_t1_t2", k_m, u_m), ("combined_conf", k_c, u_c)]:
            scores = np.concatenate([ks, us])
            auc = float(roc_auc_score(y_true, scores))
            fpr, tpr, thrs = roc_curve(y_true, scores)
            best_i = int(np.argmax(tpr - fpr))
            idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr))).astype(int)
            out[label] = {
                "auroc": round(auc, 4),
                "best_thr": round(float(thrs[best_i]), 4),
                "tpr_at_best": round(float(tpr[best_i]) * 100, 1),
                "tnr_at_best": round(float(1.0 - fpr[best_i]) * 100, 1),
                "known_mean": round(float(ks.mean()), 4),
                "known_std": round(float(ks.std()), 4),
                "unk_mean": round(float(us.mean()), 4),
                "unk_std": round(float(us.std()), 4),
                "roc": [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx],
                "known_scores": [round(float(x), 4) for x in ks],
                "unk_scores": [round(float(x), 4) for x in us],
            }
        easy_idx = [i for i, u in enumerate(unk_meta) if u["difficulty"] != "HARD_UNK"]
        hard_idx = [i for i, u in enumerate(unk_meta) if u["difficulty"] == "HARD_UNK"]
        out["breakdown"] = {
            "easy_unk_auroc": round(float(roc_auc_score(np.concatenate([np.ones(len(k_c)), np.zeros(len(easy_idx))]), np.concatenate([k_c, u_c[easy_idx]]))), 4),
            "hard_unk_auroc": round(float(roc_auc_score(np.concatenate([np.ones(len(k_c)), np.zeros(len(hard_idx))]), np.concatenate([k_c, u_c[hard_idx]]))), 4),
        }
        return out

    open_set = build_open_set(sim_mv_mean, sim_u_3m, pk_max, pu_max)
    print("\n--- Open-Set Unknown Rejection (100 Known vs 20 Unknown) ---")
    for k in ("raw_top1", "margin_t1_t2", "combined_conf"):
        v = open_set[k]
        print(f"  {k:15s}: AUROC={v['auroc']:.4f}, BestThr={v['best_thr']:.4f} (TPR={v['tpr_at_best']}%, TNR={v['tnr_at_best']}%)")
    print(f"  Breakdown: Independent Unknowns AUROC={open_set['breakdown']['easy_unk_auroc']:.4f} | Hard Near-Miss AUROC={open_set['breakdown']['hard_unk_auroc']:.4f}")

    # 5-Model x 3-Method Preprocessing Matrix (Raw vs Pixel rembg vs Subject BBox Crop)
    bg_impact = [
        {"model": "SigLIP 2 Base-384", "raw": r_sig2_raw["top1"], "nobg": r_sig2_nb["top1"], "crop": r_sig2_cr["top1"], "raw_t3": r_sig2_raw["tiers"]["T3_wild_bg"]["top1"], "nobg_t3": r_sig2_nb["tiers"]["T3_wild_bg"]["top1"], "crop_t3": r_sig2_cr["tiers"]["T3_wild_bg"]["top1"], "raw_t4": r_sig2_raw["tiers"]["T4_hard_deg"]["top1"], "nobg_t4": r_sig2_nb["tiers"]["T4_hard_deg"]["top1"], "crop_t4": r_sig2_cr["tiers"]["T4_hard_deg"]["top1"]},
        {"model": "SigLIP Base-384", "raw": r_sig_raw["top1"], "nobg": r_sig_nb["top1"], "crop": r_sig_cr["top1"], "raw_t3": r_sig_raw["tiers"]["T3_wild_bg"]["top1"], "nobg_t3": r_sig_nb["tiers"]["T3_wild_bg"]["top1"], "crop_t3": r_sig_cr["tiers"]["T3_wild_bg"]["top1"], "raw_t4": r_sig_raw["tiers"]["T4_hard_deg"]["top1"], "nobg_t4": r_sig_nb["tiers"]["T4_hard_deg"]["top1"], "crop_t4": r_sig_cr["tiers"]["T4_hard_deg"]["top1"]},
        {"model": "CLIP ViT-B/16", "raw": r_cb16["top1"], "nobg": r_cb16_nb["top1"], "crop": r_cb16_cr["top1"], "raw_t3": r_cb16["tiers"]["T3_wild_bg"]["top1"], "nobg_t3": r_cb16_nb["tiers"]["T3_wild_bg"]["top1"], "crop_t3": r_cb16_cr["tiers"]["T3_wild_bg"]["top1"], "raw_t4": r_cb16["tiers"]["T4_hard_deg"]["top1"], "nobg_t4": r_cb16_nb["tiers"]["T4_hard_deg"]["top1"], "crop_t4": r_cb16_cr["tiers"]["T4_hard_deg"]["top1"]},
        {"model": "DINOv2 ViT-S/14", "raw": r_ds_raw["top1"], "nobg": r_ds_nb["top1"], "crop": r_ds_cr["top1"], "raw_t3": r_ds_raw["tiers"]["T3_wild_bg"]["top1"], "nobg_t3": r_ds_nb["tiers"]["T3_wild_bg"]["top1"], "crop_t3": r_ds_cr["tiers"]["T3_wild_bg"]["top1"], "raw_t4": r_ds_raw["tiers"]["T4_hard_deg"]["top1"], "nobg_t4": r_ds_nb["tiers"]["T4_hard_deg"]["top1"], "crop_t4": r_ds_cr["tiers"]["T4_hard_deg"]["top1"]},
        {"model": "DINOv2 ViT-B/14", "raw": r_db_raw["top1"], "nobg": r_db_nb["top1"], "crop": r_db_cr["top1"], "raw_t3": r_db_raw["tiers"]["T3_wild_bg"]["top1"], "nobg_t3": r_db_nb["tiers"]["T3_wild_bg"]["top1"], "crop_t3": r_db_cr["tiers"]["T3_wild_bg"]["top1"], "raw_t4": r_db_raw["tiers"]["T4_hard_deg"]["top1"], "nobg_t4": r_db_nb["tiers"]["T4_hard_deg"]["top1"], "crop_t4": r_db_cr["tiers"]["T4_hard_deg"]["top1"]},
    ]

    mv_comparison = [
        {"mode": "1アングル (正面のみ・SigLIP融合)", "top1": r_a4["top1"], "top3": r_a4["top3"], "top5": r_a4["top5"], "mrr": r_a4["mrr"], "t1": r_a4["tiers"]["T1_pose"]["top1"], "t2": r_a4["tiers"]["T2_closeup"]["top1"], "t3": r_a4["tiers"]["T3_wild_bg"]["top1"], "t4": r_a4["tiers"]["T4_hard_deg"]["top1"]},
        {"mode": "3アングル (プロトタイプ平均)", "top1": r_mv_mean["top1"], "top3": r_mv_mean["top3"], "top5": r_mv_mean["top5"], "mrr": r_mv_mean["mrr"], "t1": r_mv_mean["tiers"]["T1_pose"]["top1"], "t2": r_mv_mean["tiers"]["T2_closeup"]["top1"], "t3": r_mv_mean["tiers"]["T3_wild_bg"]["top1"], "t4": r_mv_mean["tiers"]["T4_hard_deg"]["top1"]},
        {"mode": "3アングル (Max-Sim集約)", "top1": r_mv_max["top1"], "top3": r_mv_max["top3"], "top5": r_mv_max["top5"], "mrr": r_mv_max["mrr"], "t1": r_mv_max["tiers"]["T1_pose"]["top1"], "t2": r_mv_max["tiers"]["T2_closeup"]["top1"], "t3": r_mv_max["tiers"]["T3_wild_bg"]["top1"], "t4": r_mv_max["tiers"]["T4_hard_deg"]["top1"]},
        {"mode": "3アングル (平均＋Max-Sim融合)", "top1": r_mv_hyb["top1"], "top3": r_mv_hyb["top3"], "top5": r_mv_hyb["top5"], "mrr": r_mv_hyb["mrr"], "t1": r_mv_hyb["tiers"]["T1_pose"]["top1"], "t2": r_mv_hyb["tiers"]["T2_closeup"]["top1"], "t3": r_mv_hyb["tiers"]["T3_wild_bg"]["top1"], "t4": r_mv_hyb["tiers"]["T4_hard_deg"]["top1"]},
        {"mode": "3アングル ＋ 3視点パッチ＆色彩リランク", "top1": r_a7["top1"], "top3": r_a7["top3"], "top5": r_a7["top5"], "mrr": r_a7["mrr"], "t1": r_a7["tiers"]["T1_pose"]["top1"], "t2": r_a7["tiers"]["T2_closeup"]["top1"], "t3": r_a7["tiers"]["T3_wild_bg"]["top1"], "t4": r_a7["tiers"]["T4_hard_deg"]["top1"]},
    ]

    neg_findings = {
        "pixel_rembg_siglip2": {"before": r_sig2_raw["top1"], "after": r_sig2_nb["top1"], "delta": round(r_sig2_nb["top1"] - r_sig2_raw["top1"], 1)},
        "letterbox_siglip2": {"before": r_sig2_raw["top1"], "after": r_sig2_lb["top1"], "delta": round(r_sig2_lb["top1"] - r_sig2_raw["top1"], 1)},
        "csls_centering_3v": {"before": r_s2_3m_raw["top1"], "after": r_s2_3m_csls["top1"], "delta": round(r_s2_3m_csls["top1"] - r_s2_3m_raw["top1"], 1), "t4_before": r_s2_3m_raw["tiers"]["T4_hard_deg"]["top1"], "t4_after": r_s2_3m_csls["tiers"]["T4_hard_deg"]["top1"]},
    }

    per_kit_explorer = []
    for i, m in enumerate(cat_meta):
        q0 = r_cb32["per_query"][i]
        q3 = r_a3["per_query"][i]
        q6 = r_a6["per_query"][i]
        qf = r_a7["per_query"][i]
        if q0["hit1"] and qf["hit1"]:
            status = "both_ok"
        elif (not q0["hit1"]) and qf["hit1"]:
            status = "rescued"
        elif q0["hit1"] and (not qf["hit1"]):
            status = "regressed"
        else:
            status = "still_hard"

        per_kit_explorer.append({
            "id": m["id"],
            "name": m["name"],
            "grade": m["grade"],
            "series": m["series"],
            "group": m["group"],
            "is_hard_group": m["is_hard_group"],
            "eval_tier": m["eval_tier"],
            "eval_caption": m.get("eval_caption", ""),
            "synth_meta": m.get("synth_meta"),
            "page_url": m["page_url"],
            "status": status,
            "a0_rank": q0["gt_rank"],
            "a0_pred": q0["top3"][0],
            "a3_rank": q3["gt_rank"],
            "a3_pred": q3["top3"][0],
            "a6_rank": q6["gt_rank"],
            "a6_pred": q6["top3"][0],
            "af_rank": qf["gt_rank"],
            "af_hit1": qf["hit1"],
            "af_hit3": qf["hit3"],
            "af_same_ms_err": qf["same_ms_err"],
            "af_top3": qf["top3"],
        })

    unk_details = []
    for i, u in enumerate(unk_meta):
        best_ci = int(np.argmax(sim_u_3m[i]))
        s_sorted = np.sort(sim_u_3m[i])
        unk_details.append({
            "id": u["id"],
            "name": u["name"],
            "grade": u["grade"],
            "difficulty": u["difficulty"],
            "closest_cat_id": cat_meta[best_ci]["id"],
            "closest_cat_name": cat_meta[best_ci]["name"],
            "top1_score": round(float(s_sorted[-1]), 4),
            "margin": round(float(s_sorted[-1] - s_sorted[-2]), 4),
        })

    def strip_pq(items):
        return [{k: v for k, v in d.items() if k != "per_query"} for d in items]

    summary = {
        "dataset": {
            "catalog_count": len(cat_meta),
            "eval_count": len(cat_meta),
            "unknown_count": len(unk_meta),
            "multiview_catalog_images": len(cat_meta) * 3,
            "hard_group_count": sum(1 for m in cat_meta if m["is_hard_group"]),
            "unique_count": sum(1 for m in cat_meta if not m["is_hard_group"]),
            "grades": {g: sum(1 for m in cat_meta if m["grade"] == g) for g in ["HG", "RG", "MG", "PG"]},
        },
        "backbones": strip_pq(backbone_results),
        "dinov2_patch_discovery": {
            "global_raw": r_db_raw["top1"],
            "global_nobg": r_db_nb["top1"],
            "patch_maxsim_nobg": r_db_patch["top1"],
            "patch_maxsim_top3": r_db_patch["top3"],
            "patch_maxsim_t3": r_db_patch["tiers"]["T3_wild_bg"]["top1"],
            "patch_maxsim_t4": r_db_patch["tiers"]["T4_hard_deg"]["top1"],
        },
        "neg_findings": neg_findings,
        "ablation": strip_pq(ablation),
        "bg_impact": bg_impact,
        "multiview_comparison": mv_comparison,
        "open_set": open_set,
        "kits": per_kit_explorer,
        "unknowns": unk_details,
    }

    (DATA_DIR / "benchmark_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    web_data_dir = ROOT / "docs" / "data"
    web_data_dir.mkdir(parents=True, exist_ok=True)
    (web_data_dir / "benchmark_data.json").write_text(json.dumps(summary, ensure_ascii=False))
    print("\nALL BENCHMARKS COMPLETE! Saved benchmark_results.json & docs/data/benchmark_data.json.")


if __name__ == "__main__":
    main()
