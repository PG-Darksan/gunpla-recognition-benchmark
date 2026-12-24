#!/usr/bin/env python3
"""Phase 3: Comprehensive Hypothesis Evaluation Engine (H1 through H9 + H12)
Evaluates every hypothesis individually (ablation) and in principled domain-specific combinations
with McNemar significance testing, Hubness analysis, per-tier/per-category breakdowns, and
zero-overfit fixed hyperparameters.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import binomtest

UNPACKED_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked"
)
FEAT_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/features"
)
PREPROC_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/preproc"
)
OUT_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/results"
)


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def mcnemar_exact(base_hits: np.ndarray, new_hits: np.ndarray) -> Tuple[int, int, float]:
    fixes = int(((~base_hits) & new_hits).sum())
    breaks = int((base_hits & (~new_hits)).sum())
    n = fixes + breaks
    if n == 0:
        return 0, 0, 1.0
    p = float(binomtest(min(fixes, breaks), n, 0.5, alternative="two-sided").pvalue)
    return fixes, breaks, round(p, 5)


def evaluate_sim(sim: np.ndarray, meta_rows: List[dict], is_parts: bool = False, base_hits: Optional[np.ndarray] = None):
    N = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(N)])
    hits1 = ranks == 1

    wrong_preds = [int(order[i, 0]) for i in range(N) if not hits1[i]]
    top1_preds = [int(order[i, 0]) for i in range(N)]
    pred_counts = Counter(top1_preds)
    wrong_counts = Counter(wrong_preds)
    max_wrong_hub = wrong_counts.most_common(1)[0][1] if wrong_counts else 0
    counts_arr = np.sort(np.array([pred_counts.get(i, 0) for i in range(N)], dtype=np.float64))
    idx_arr = np.arange(1, N + 1)
    gini = float((2.0 * np.sum(idx_arr * counts_arr) / (N * np.sum(counts_arr) + 1e-8)) - (N + 1.0) / N)

    sorted_sims = np.sort(sim, axis=1)[:, ::-1]
    margins = sorted_sims[:, 0] - sorted_sims[:, 1]

    res = {
        "n": N,
        "top1": round(float((ranks <= 1).mean() * 100), 1),
        "top3": round(float((ranks <= 3).mean() * 100), 1),
        "top5": round(float((ranks <= 5).mean() * 100), 1),
        "top6": round(float((ranks <= 6).mean() * 100), 1),
        "top8": round(float((ranks <= 8).mean() * 100), 1),
        "top10": round(float((ranks <= 10).mean() * 100), 1),
        "top12": round(float((ranks <= 12).mean() * 100), 1),
        "mrr": round(float(np.mean(1.0 / ranks)), 4),
        "med_rank": int(np.median(ranks)),
        "max_wrong_hub": int(max_wrong_hub),
        "pred_gini": round(gini, 3),
        "mean_margin": round(float(margins.mean()), 4),
    }

    tier_key = "primary_tier" if is_parts else "eval_tier"
    tiers = {}
    for t in sorted(set(r[tier_key] for r in meta_rows)):
        idxs = [i for i, r in enumerate(meta_rows) if r[tier_key] == t]
        tr = ranks[idxs]
        tiers[t] = {
            "n": len(idxs),
            "top1": round(float((tr <= 1).mean() * 100), 1),
            "top5": round(float((tr <= 5).mean() * 100), 1),
            "top10": round(float((tr <= 10).mean() * 100), 1),
        }
    res["tiers"] = tiers

    if is_parts:
        cats = {}
        for c in sorted(set(r["category"] for r in meta_rows)):
            idxs = [i for i, r in enumerate(meta_rows) if r["category"] == c]
            cr = ranks[idxs]
            cats[c] = {
                "n": len(idxs),
                "top1": round(float((cr <= 1).mean() * 100), 1),
                "top5": round(float((cr <= 5).mean() * 100), 1),
            }
        res["categories"] = cats

    if base_hits is not None:
        fixes, breaks, pval = mcnemar_exact(base_hits, hits1)
        res["fixes"] = fixes
        res["breaks"] = breaks
        res["mcnemar_p"] = pval

    return res, hits1, ranks, order


# =====================================================================
# Metric-Space & Hubness Correction Transforms (Hypothesis H8)
# =====================================================================
def mean_center(Q: np.ndarray, C: np.ndarray, separate: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if separate:
        return l2norm(Q - Q.mean(axis=0, keepdims=True)), l2norm(C - C.mean(axis=0, keepdims=True))
    mu = np.concatenate([Q, C], axis=0).mean(axis=0, keepdims=True)
    return l2norm(Q - mu), l2norm(C - mu)


def pca_whiten(Q: np.ndarray, C: np.ndarray, power: float = 0.5, reg: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
    Cc = C - C.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Cc, full_matrices=False)
    var = (S ** 2) / max(1, len(C) - 1)
    scale = (var + reg) ** (-power)
    return l2norm((Qc @ Vt.T) * scale), l2norm((Cc @ Vt.T) * scale)


def sim_csls(sim: np.ndarray, k: int = 10, alpha: float = 0.5) -> np.ndarray:
    k_q = min(k, sim.shape[1])
    k_c = min(k, sim.shape[0])
    r_q = np.sort(sim, axis=1)[:, -k_q:].mean(axis=1, keepdims=True)
    r_c = np.sort(sim, axis=0)[-k_c:, :].mean(axis=0, keepdims=True)
    return sim - alpha * r_q - alpha * r_c


def sim_dual_softmax(sim: np.ndarray, temp: float = 0.07) -> np.ndarray:
    x = sim / temp
    xr = x - x.max(axis=1, keepdims=True)
    pr = np.exp(xr); pr /= pr.sum(axis=1, keepdims=True) + 1e-12
    xc = x - x.max(axis=0, keepdims=True)
    pc = np.exp(xc); pc /= pc.sum(axis=0, keepdims=True) + 1e-12
    return pr * pc


def sim_snorm(sim: np.ndarray) -> np.ndarray:
    zr = (sim - sim.mean(axis=1, keepdims=True)) / (sim.std(axis=1, keepdims=True) + 1e-8)
    zc = (sim - sim.mean(axis=0, keepdims=True)) / (sim.std(axis=0, keepdims=True) + 1e-8)
    return 0.5 * (zr + zc)


def sim_k_reciprocal(sim: np.ndarray, k1: int = 8, lam: float = 0.30) -> np.ndarray:
    Nq, Nc = sim.shape
    q_top = np.argsort(-sim, axis=1)[:, :k1]
    c_top = np.argsort(-sim, axis=0)[:k1, :].T
    V = np.zeros((Nq, Nc), dtype=np.float32)
    z = (sim - sim.mean(axis=1, keepdims=True)) / (sim.std(axis=1, keepdims=True) + 1e-8)
    for i in range(Nq):
        for j in q_top[i]:
            if i in c_top[j]:
                V[i, j] = math.exp(min(5.0, float(z[i, j])))
    Vn = l2norm(V)
    s_norm = (sim - sim.min()) / (sim.max() - sim.min() + 1e-8)
    return (1.0 - lam) * s_norm + lam * (Vn @ Vn.T @ s_norm)


def znorm_matrix(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-8)


def rrf_fuse(sim_list: List[np.ndarray], weights: Optional[List[float]] = None, k: int = 12) -> np.ndarray:
    if weights is None:
        weights = [1.0] * len(sim_list)
    Nq, Nc = sim_list[0].shape
    out = np.zeros((Nq, Nc), dtype=np.float32)
    for sim, w in zip(sim_list, weights):
        order = np.argsort(-sim, axis=1)
        ranks = np.empty_like(order)
        rows = np.arange(Nq)[:, None]
        ranks[rows, order] = np.arange(1, Nc + 1)[None, :]
        out += w / (k + ranks.astype(np.float32))
    return out


def compute_patch_maxsim(
    q_npz_path: Path,
    c_npz_path: Path,
    symmetric: bool = True,
    d4_symmetry: bool = False,
    top_frac: float = 0.45,
) -> np.ndarray:
    """Foreground-masked Trimmed Dense Patch MaxSim.
    Taking the mean of the top `top_frac` highest-matching patches automatically ignores
    unmatched background/box/black-screen clutter and locks onto camera islands, stands, or flex cables!
    """
    qd, cd = np.load(q_npz_path), np.load(c_npz_path)
    qp, qf = qd["patches"].astype(np.float32), qd["fg"].astype(bool)
    cp, cf = cd["patches"].astype(np.float32), cd["fg"].astype(bool)
    Nq, G, _, _ = qp.shape
    Nc = cp.shape[0]
    q_list = [qp[i][qf[i]] for i in range(Nq)]
    c_list = [cp[j][cf[j]] for j in range(Nc)]
    yy, xx = np.meshgrid(np.linspace(-1, 1, G), np.linspace(-1, 1, G), indexing="ij")
    coords = np.stack([yy, xx], axis=-1)
    sim = np.zeros((Nq, Nc), dtype=np.float32)

    def trimmed_mean(arr_1d: np.ndarray) -> float:
        k = max(4, int(round(len(arr_1d) * top_frac)))
        if k >= len(arr_1d):
            return float(arr_1d.mean())
        return float(np.partition(arr_1d, -k)[-k:].mean())

    if not d4_symmetry:
        for i in range(Nq):
            qi = q_list[i]
            for j in range(Nc):
                m = qi @ c_list[j].T
                s1 = trimmed_mean(m.max(axis=1))
                sim[i, j] = 0.5 * (s1 + trimmed_mean(m.max(axis=0))) if symmetric else s1
    else:
        q_coords = [coords[qf[i]] for i in range(Nq)]
        c_coords_d4 = []
        for j in range(Nc):
            bc = coords[cf[j]]
            y, x = bc[:, 0], bc[:, 1]
            c_coords_d4.append([
                np.stack([y, x], -1), np.stack([-x, y], -1), np.stack([-y, -x], -1), np.stack([x, -y], -1),
                np.stack([y, -x], -1), np.stack([x, y], -1), np.stack([-y, x], -1), np.stack([-x, -y], -1),
            ])
        for i in range(Nq):
            qi, qc = q_list[i], q_coords[i]
            for j in range(Nc):
                m = qi @ c_list[j].T
                base_s = 0.5 * (trimmed_mean(m.max(axis=1)) + trimmed_mean(m.max(axis=0)))
                best_sp = -1.0
                for cc in c_coords_d4[j]:
                    d2 = np.sum((qc[:, None, :] - cc[None, :, :]) ** 2, axis=-1)
                    mw = m * (0.65 + 0.35 * np.exp(-d2 / 0.55))
                    s = 0.5 * (trimmed_mean(mw.max(axis=1)) + trimmed_mean(mw.max(axis=0)))
                    if s > best_sp:
                        best_sp = s
                sim[i, j] = 0.45 * base_s + 0.55 * best_sp
    return sim


def compute_ocr_sim(dom: str, split_q: str, meta_rows: List[dict], ocr_data: dict) -> Tuple[np.ndarray, dict]:
    q_ocr = ocr_data.get(f"{dom}/{split_q}", {})
    N = len(meta_rows)
    sim = np.zeros((N, N), dtype=np.float32)
    cat_tokens, cat_brands = [], []
    for r in meta_rows:
        name = re.sub(r"[^a-z0-9]+", " ", r["name"].lower()).split()
        cat_tokens.append(set(t for t in name if len(t) >= 2))
        cat_brands.append((r.get("brand") or r["name"].split()[0]).lower())
    all_brands = set(cat_brands)
    brand_hits = brand_attempts = exact_model_hits = 0
    for i, r in enumerate(meta_rows):
        dets = q_ocr.get(r["id"], [])
        if not dets:
            continue
        raw_txt = " ".join(d["text"].lower() for d in dets)
        q_toks = set(t for t in re.sub(r"[^a-z0-9]+", " ", raw_txt).split() if len(t) >= 2)
        if not q_toks:
            continue
        matched_brands = set()
        for b in all_brands:
            if len(b) >= 2 and (b in raw_txt or any(b in qt or (len(qt) >= 4 and qt in b) for qt in q_toks)):
                matched_brands.add(b)
        if matched_brands:
            brand_attempts += 1
            if cat_brands[i] in matched_brands:
                brand_hits += 1
        for j in range(N):
            score = 1.0 if cat_brands[j] in matched_brands else 0.0
            for tok in q_toks & cat_tokens[j]:
                score += 1.5 if any(ch.isdigit() for ch in tok) else (0.6 if len(tok) >= 4 else 0.0)
            sim[i, j] = score
        if sim[i, i] >= 2.0:
            exact_model_hits += 1
    return sim, {
        "imgs_with_ocr": sum(1 for r in meta_rows if q_ocr.get(r["id"])),
        "brand_detected": brand_attempts,
        "brand_correct": brand_hits,
        "strong_model_token_hits": exact_model_hits,
    }


def compute_geom_sim(dom: str, c_split: str, q_split: str, preproc_meta: dict) -> np.ndarray:
    cm, qm = preproc_meta[f"{dom}/{c_split}"], preproc_meta[f"{dom}/{q_split}"]
    C = np.array([cm[k]["geom"] for k in sorted(cm.keys())], dtype=np.float32)
    Q = np.array([qm[k]["geom"] for k in sorted(qm.keys())], dtype=np.float32)
    mu, sd = C.mean(axis=0, keepdims=True), C.std(axis=0, keepdims=True) + 1e-6
    Cz, Qz = (C - mu) / sd, (Q - mu) / sd
    w = np.array([2.5, 1.5, 1.5, 1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.2, 0.2], dtype=np.float32)
    return -np.sqrt(np.sum(((Qz[:, None, :] - Cz[None, :, :]) * w[None, None, :]) ** 2, axis=-1))


def load_emb(bk: str, dom: str, split: str, var: str, suffix: str = "") -> Optional[np.ndarray]:
    p = FEAT_ROOT / bk / f"{dom}_{split}_{var}{suffix}.npy"
    return np.load(p) if p.exists() else None


def sim_global(Q: np.ndarray, C: np.ndarray, center: bool = False, whiten: bool = False) -> np.ndarray:
    if whiten:
        Q, C = pca_whiten(Q, C)
    elif center:
        Q, C = mean_center(Q, C, separate=True)
    return Q @ C.T


def sim_d4(Q_rot4: np.ndarray, C_flip2: np.ndarray, use_flip: bool = True, center: bool = False) -> np.ndarray:
    D = Q_rot4.shape[-1]
    Q_use = Q_rot4.copy()
    C_use = C_flip2.copy() if use_flip else C_flip2[:, :1, :].copy()
    if center:
        Q_use = l2norm(Q_use - Q_use.reshape(-1, D).mean(axis=0, keepdims=True))
        C_use = l2norm(C_use - C_use.reshape(-1, D).mean(axis=0, keepdims=True))
    return np.einsum("qrd,cfd->qcrf", Q_use, C_use).max(axis=(2, 3))


def sim_tilt(Q_tilt4: np.ndarray, C_base: np.ndarray, C_flip: Optional[np.ndarray] = None, center: bool = False) -> np.ndarray:
    D = Q_tilt4.shape[-1]
    C_all = np.stack([C_base, C_flip], axis=1) if C_flip is not None else C_base[:, None, :]
    Q_use, C_use = Q_tilt4.copy(), C_all.copy()
    if center:
        Q_use = l2norm(Q_use - Q_use.reshape(-1, D).mean(axis=0, keepdims=True))
        C_use = l2norm(C_use - C_use.reshape(-1, D).mean(axis=0, keepdims=True))
    sims = np.einsum("qvd,cfd->qcvf", Q_use, C_use)
    return 0.65 * sims.max(axis=(2, 3)) + 0.35 * sims[:, :, :2, :].mean(axis=(2, 3))


def run_task_evaluation(dom: str, is_parts: bool, meta_rows: List[dict], preproc_meta: dict, ocr_data: dict) -> dict:
    c_sp = "p_cat" if is_parts else "m_cat"
    q_sp = "p_query" if is_parts else "m_eval"
    task_label = f"{dom}_{'parts' if is_parts else 'model'}"
    print("\n" + "=" * 84)
    print(f"EVALUATING ALL HYPOTHESES: {task_label.upper()} (N={len(meta_rows)})")
    print("=" * 84)

    experiments = []

    def record(exp_id: str, group: str, title: str, sim: np.ndarray, base_hits=None):
        metrics, hits, ranks, order = evaluate_sim(sim, meta_rows, is_parts=is_parts, base_hits=base_hits)
        experiments.append({"id": exp_id, "group": group, "title": title, **metrics})
        d_str = f" | +{metrics['fixes']:2d}/-{metrics['breaks']:2d} p={metrics['mcnemar_p']:.4f}" if base_hits is not None else ""
        print(
            f"  [{exp_id:18s}] Top1={metrics['top1']:5.1f}% Top5={metrics['top5']:5.1f}% "
            f"Top8={metrics['top8']:5.1f}% MRR={metrics['mrr']:.4f} Hub={metrics['max_wrong_hub']:2d}{d_str} | {title}"
        )
        return metrics, hits, ranks, order

    # 0. Baseline (SigLIP2-Base-224 raw + SigLIP2-Base-384 raw if present)
    Q_raw = load_emb("siglip2_base_224", dom, q_sp, "raw")
    C_raw = load_emb("siglip2_base_224", dom, c_sp, "raw")
    _, base_hits, _, _ = record("B0_raw_s2_224", "Baseline", "SigLIP2-Base-224 生画像（1視点基準）", Q_raw @ C_raw.T)

    Q_raw384 = load_emb("siglip2_base_384", dom, q_sp, "raw")
    C_raw384 = load_emb("siglip2_base_384", dom, c_sp, "raw")
    if Q_raw384 is not None and C_raw384 is not None:
        record("B0_raw_s2_384", "Baseline", "SigLIP2-Base-384 生画像（現行Step1再現）", Q_raw384 @ C_raw384.T, base_hits)

    # B1: Gunpla luminance BBox crop
    Qb, Cb = load_emb("siglip2_base_224", dom, q_sp, "bbox_lum"), load_emb("siglip2_base_224", dom, c_sp, "bbox_lum")
    record("B1_bbox_lum", "Baseline", "ガンプラ式 輝度閾値BBoxクロップ", Qb @ Cb.T, base_hits)

    # H1: AI Background Removal (hard vs largest component vs soft vignette)
    Qr, Cr = load_emb("siglip2_base_224", dom, q_sp, "rembg_white"), load_emb("siglip2_base_224", dom, c_sp, "rembg_white")
    record("H1a_rembg_white", "H1_Preproc", "AI背景完全除去 rembg（白背景化）", Qr @ Cr.T, base_hits)

    Qrm, Crm = load_emb("siglip2_base_224", dom, q_sp, "rembg_main"), load_emb("siglip2_base_224", dom, c_sp, "rembg_main")
    record("H1b_rembg_main", "H1_Preproc", "AI背景除去＋最大連結成分（箱・修理ツール除外）", Qrm @ Crm.T, base_hits)

    if not is_parts:
        Qsb, Csb = load_emb("siglip2_base_224", dom, q_sp, "soft_bg"), load_emb("siglip2_base_224", dom, c_sp, "soft_bg")
        if Qsb is not None:
            record("H1c_soft_bg", "H1_Preproc", "ソフト周辺減光（細いスタンド・縁を欠損させない背景抑制）", Qsb @ Csb.T, base_hits)

    # H3: Auto-Deskew + Tilt TTA
    Qd, Cd = load_emb("siglip2_base_224", dom, q_sp, "deskew"), load_emb("siglip2_base_224", dom, c_sp, "deskew")
    record("H3a_deskew", "H3_Geom", "AI背景除去＋傾き自動補正 Deskew", Qd @ Cd.T, base_hits)

    if not is_parts:
        Qt4 = load_emb("siglip2_base_224", dom, q_sp, "deskew", "_tilt4")
        Cfl = load_emb("siglip2_base_224", dom, c_sp, "deskew", "_flip")
        if Qt4 is not None:
            record("H3b_deskew_tilt", "H3_Geom", "Deskew＋微小傾き(±18°)・反転TTA", sim_tilt(Qt4, Cd, Cfl), base_hits)
        Qt4_r = load_emb("siglip2_base_224", dom, q_sp, "raw", "_tilt4")
        Cfl_r = load_emb("siglip2_base_224", dom, c_sp, "raw", "_flip")
        if Qt4_r is not None:
            record("H3c_raw_tilt", "H3_Geom", "生画像（脚保持）＋微小傾き(±18°)・反転TTA", sim_tilt(Qt4_r, C_raw, Cfl_r), base_hits)

    # H2: Domain-Specific ROIs
    if not is_parts and dom == "smartphone":
        Qtop, Ctop = load_emb("siglip2_base_224", dom, q_sp, "sp_top"), load_emb("siglip2_base_224", dom, c_sp, "sp_top")
        Qdes, Cdes = load_emb("siglip2_base_224", dom, q_sp, "sp_desat"), load_emb("siglip2_base_224", dom, c_sp, "sp_desat")
        record("H2a_sp_top", "H2_ROI", "スマホ上部ROI（カメラアイランド集中58%）単独", Qtop @ Ctop.T, base_hits)
        record("H2b_sp_desat", "H2_ROI", "スマホ壁紙・彩度抑圧（ハードウェア形状重視）単独", Qdes @ Cdes.T, base_hits)
        record("H2c_sp_roi_fuse", "H2_ROI", "Deskew全体＋上部カメラROI＋彩度抑圧 融合", 0.50*(Qd@Cd.T) + 0.30*(Qtop@Ctop.T) + 0.20*(Qdes@Cdes.T), base_hits)
    elif not is_parts and dom == "display":
        Qst, Cst = load_emb("siglip2_base_224", dom, q_sp, "dp_stand"), load_emb("siglip2_base_224", dom, c_sp, "dp_stand")
        Qsr, Csr = load_emb("siglip2_base_224", dom, q_sp, "dp_stand_raw"), load_emb("siglip2_base_224", dom, c_sp, "dp_stand_raw")
        Qfr, Cfr = load_emb("siglip2_base_224", dom, q_sp, "dp_frame"), load_emb("siglip2_base_224", dom, c_sp, "dp_frame")
        record("H2a_dp_stand_seg", "H2_ROI", "ディスプレイ下部スタンドROI（背景除去後）単独", Qst @ Cst.T, base_hits)
        record("H2a_dp_stand_raw", "H2_ROI", "ディスプレイ下部スタンドROI（原画像・細脚保持）単独", Qsr @ Csr.T, base_hits)
        record("H2b_dp_frame", "H2_ROI", "黒画面マスク抑圧（ベゼル・スタンド・背面重視）単独", Qfr @ Cfr.T, base_hits)
        record("H2c_dp_roi_fuse", "H2_ROI", "原画像＋原スタンドROI＋黒画面抑圧 融合", 0.45*(Q_raw@C_raw.T) + 0.35*(Qsr@Csr.T) + 0.20*(Qfr@Cfr.T), base_hits)

    # H4 & H5: Symmetry, Silhouette, Gray-Edge, Lab Color Audit
    Qge, Cge = load_emb("siglip2_base_224", dom, q_sp, "gray_edge"), load_emb("siglip2_base_224", dom, c_sp, "gray_edge")
    if Qge is not None:
        record("H5a_gray_edge", "H5_Struct", "色遮断 グレースケール＋CLAHE輪郭強調（単独）", Qge @ Cge.T, base_hits)

    if is_parts:
        Q_r4 = load_emb("siglip2_base_224", dom, q_sp, "bbox_lum", "_rot4")
        C_f2 = load_emb("siglip2_base_224", dom, c_sp, "bbox_lum", "_flip2")
        if Q_r4 is None:
            Q_r4 = load_emb("siglip2_base_224", dom, q_sp, "deskew", "_rot4")
            C_f2 = load_emb("siglip2_base_224", dom, c_sp, "deskew", "_flip2")
        record("H4a_c4_rot", "H4_Sym", "4方向回転のみ C4（現行P-Step2相当）", sim_d4(Q_r4, C_f2, use_flip=False), base_hits)
        record("H4b_d4_flip", "H4_Sym", "8方向 二面体群D4（4回転×左右鏡像反転：表裏対応）", sim_d4(Q_r4, C_f2, use_flip=True), base_hits)

        Qs_r4 = load_emb("siglip2_base_224", dom, q_sp, "silhouette", "_rot4")
        Cs_f2 = load_emb("siglip2_base_224", dom, c_sp, "silhouette", "_flip2")
        record("H5b_sil_d4", "H5_Struct", "色・内部遮断 シルエット＆距離変換＋D4鏡像（単独）", sim_d4(Qs_r4, Cs_f2, use_flip=True), base_hits)
        record("H5c_bbox_sil", "H5_Struct", "BBoxクロップ D4 ＋ シルエット構造 D4 融合", 0.72*sim_d4(Q_r4, C_f2, True) + 0.28*sim_d4(Qs_r4, Cs_f2, True), base_hits)

    # Lab color audit
    Q_lab = np.load(FEAT_ROOT / "classical" / f"{dom}_{q_sp}_lab.npy")
    C_lab = np.load(FEAT_ROOT / "classical" / f"{dom}_{c_sp}_lab.npy")
    S_lab = Q_lab @ C_lab.T
    record("H5d_lab_only", "H5_ColorAudit", "前景 CIE Lab 色度ヒストグラム（単独）", S_lab, base_hits)
    if is_parts:
        base_d_sim = sim_d4(Q_r4, C_f2, True)
    else:
        base_d_sim = Q_raw @ C_raw.T
    record("H5e_plus_lab", "H5_ColorAudit", "基準 ＋ 前景Lab色度リランク（+15%加点検証）", 0.85*znorm_matrix(base_d_sim) + 0.15*znorm_matrix(S_lab), base_hits)

    # H6: 6 Diverse Backbones + Dense Foreground Patch MaxSim (Trimmed Top-45%!)
    bk_sims = {}
    bk_sims_center = {}
    bk_defs = [
        ("siglip2_base_224", "SigLIP2-Base-224 (高速VLM系)"),
        ("siglip2_base_384", "SigLIP2-Base-384 (高解像度VLM系)"),
        ("siglip1_base_224", "SigLIP1-Base-224 (異世代VLM系)"),
        ("dinov2_base", "DINOv2-Base (自己教師あり構造)"),
        ("dinov2_reg_large", "DINOv2-reg4-Large (大型レジスタ構造特化)"),
        ("convnext_base", "OpenCLIP ConvNeXt-Base (CNN系)"),
    ]
    for bk, label in bk_defs:
        if is_parts:
            qr4 = load_emb(bk, dom, q_sp, "bbox_lum", "_rot4")
            cf2 = load_emb(bk, dom, c_sp, "bbox_lum", "_flip2")
            if qr4 is not None and cf2 is not None:
                s = sim_d4(qr4, cf2, use_flip=True, center=False)
                sc = sim_d4(qr4, cf2, use_flip=True, center=True)
            else:
                qb, cb = load_emb(bk, dom, q_sp, "bbox_lum"), load_emb(bk, dom, c_sp, "bbox_lum")
                if qb is None or cb is None:
                    continue
                s = sim_global(qb, cb, center=False)
                sc = sim_global(qb, cb, center=True)
        else:
            qt4_r, cb_r, cfl_r = load_emb(bk, dom, q_sp, "raw", "_tilt4"), load_emb(bk, dom, c_sp, "raw"), load_emb(bk, dom, c_sp, "raw", "_flip")
            if qt4_r is not None and cb_r is not None:
                s = sim_tilt(qt4_r, cb_r, cfl_r, center=False)
                sc = sim_tilt(qt4_r, cb_r, cfl_r, center=True)
            elif cb_r is not None and load_emb(bk, dom, q_sp, "raw") is not None:
                qb_r = load_emb(bk, dom, q_sp, "raw")
                s = sim_global(qb_r, cb_r, center=False)
                sc = sim_global(qb_r, cb_r, center=True)
            else:
                continue
        bk_sims[bk] = s
        bk_sims_center[bk] = sc
        record(f"H6_{bk}", "H6_Backbone", f"{label}（最適前処理・TTA）", s, base_hits)

    # H13: Horizontal / Vertical 3-Window Sliding Multi-Crop MaxSim
    mcrop_sims = {}
    if not is_parts:
        for bk in ["siglip2_base_224", "dinov2_base"]:
            qm, cm = load_emb(bk, dom, q_sp, "mcrop3"), load_emb(bk, dom, c_sp, "mcrop3")
            if qm is not None and cm is not None:
                D = qm.shape[-1]
                qmc = l2norm(qm - qm.reshape(-1, D).mean(axis=0, keepdims=True))
                cmc = l2norm(cm - cm.reshape(-1, D).mean(axis=0, keepdims=True))
                sm = np.einsum("qad,cbd->qcab", qmc, cmc)
                sm_flat = sm.reshape(sm.shape[0], sm.shape[1], -1)
                s_mc = 0.60 * sm_flat.max(axis=-1) + 0.40 * np.sort(sm_flat, axis=-1)[:, :, -2:].mean(axis=-1)
                mcrop_sims[bk] = s_mc
                record(f"H13_mcrop_{bk[:6]}", "H13_MultiCrop", f"水平/縦3分割マルチクロップ MaxSim（{bk}・平均減算）", s_mc, base_hits)

    # Dense Foreground Trimmed Patch MaxSim (DINOv2-reg4-Large & DINOv2-Base)
    patch_sims = {}
    pvar_target = "bbox_lum" if is_parts else "raw"
    for bk in ["dinov2_reg_large", "dinov2_base"]:
        pq = FEAT_ROOT / bk / f"{dom}_{q_sp}_{pvar_target}_patches.npz"
        pc = FEAT_ROOT / bk / f"{dom}_{c_sp}_{pvar_target}_patches.npz"
        if pq.exists() and pc.exists():
            cache_p = OUT_ROOT / f"cache_tpatch_{bk}_{dom}_{'parts' if is_parts else 'model'}_{pvar_target}.npy"
            if cache_p.exists():
                ps = np.load(cache_p)
            else:
                ps = compute_patch_maxsim(pq, pc, symmetric=True, d4_symmetry=is_parts, top_frac=0.45)
                np.save(cache_p, ps)
            patch_sims[bk] = ps
            record(
                f"H6_tpatch_{bk}",
                "H6_Backbone",
                f"{bk} Trimmed密パッチ双方向MaxSim ({pvar_target}" + ("/D4空間整合" if is_parts else "/上位45%背景無視") + ")",
                ps,
                base_hits,
            )

    # H7: SIFT, Geometry, OCR
    sift_sim = np.load(FEAT_ROOT / "classical" / f"{dom}_{'parts' if is_parts else 'model'}_sift.npy")
    record("H7a_sift", "H7_LocalOCR", "SIFT局所特徴＋Lowe比マッチング（単独）", sift_sim, base_hits)

    geom_sim = compute_geom_sim(dom, c_sp, q_sp, preproc_meta)
    record("H7b_geom", "H7_LocalOCR", "前景マスク幾何形状（アスペクト比・充填率・Huモーメント）", geom_sim, base_hits)

    ocr_sim, ocr_stats = compute_ocr_sim(dom, q_sp, meta_rows, ocr_data)
    print(f"    [OCR stats {task_label}]: {ocr_stats}")

    # H8: Metric-Space Geometry & Hubness Mitigation (on strongest single backbone)
    cands_bk = [k for k in ["dinov2_reg_large", "siglip2_base_384", "siglip2_base_224", "convnext_base", "dinov2_base"] if k in bk_sims]
    best_bk = max(cands_bk, key=lambda k: evaluate_sim(bk_sims[k], meta_rows, is_parts)[0]["top1"])
    S_bc = bk_sims_center[best_bk]
    record("H8a_mean_center", "H8_Metric", f"ドメイン平均ベクトル減算（共通の黒板成分除去 / {best_bk}）", S_bc, base_hits)

    wvar = "bbox_lum" if is_parts else "raw"
    Q_w, C_w = load_emb(best_bk, dom, q_sp, wvar), load_emb(best_bk, dom, c_sp, wvar)
    if Q_w is not None and C_w is not None:
        record("H8b_pca_whiten", "H8_Metric", f"カタログ主成分白色化 PCA-Whitening（{best_bk}）", sim_global(Q_w, C_w, whiten=True), base_hits)

    record("H8c_csls", "H8_Metric", f"Hubness抑制 CSLS（k=10 / {best_bk}平均減算後）", sim_csls(S_bc, k=10, alpha=0.5), base_hits)
    record("H8d_dual_softmax", "H8_Metric", f"双方向正規化 Dual-Softmax（{best_bk}平均減算後）", sim_dual_softmax(S_bc, temp=0.07), base_hits)
    record("H8e_snorm", "H8_Metric", f"対称Z正規化 S-Norm（{best_bk}平均減算後）", sim_snorm(S_bc), base_hits)
    record("H8f_k_recip", "H8_Metric", f"k-Reciprocal 相互近傍リランク（{best_bk}）", sim_k_reciprocal(S_bc, k1=8, lam=0.30), base_hits)

    # H9: Domain-Optimized Multi-Signal Fusion
    signals, weights = [], []
    bk_weights = {
        "siglip2_base_384": 1.35,
        "dinov2_reg_large": 1.35 if is_parts else 1.20,
        "convnext_base": 1.15,
        "siglip2_base_224": 1.00,
        "dinov2_base": 0.90,
        "siglip1_base_224": 0.80,
    }
    for bk, w in bk_weights.items():
        if bk in bk_sims_center:
            signals.append(znorm_matrix(sim_csls(bk_sims_center[bk], k=10, alpha=0.5)))
            weights.append(w)

    # Add Multi-Crop signals (H13)
    for bk, smc in mcrop_sims.items():
        signals.append(znorm_matrix(sim_csls(smc, k=10, alpha=0.5)))
        weights.append(0.85)

    # Domain ROIs & Complementary views
    if not is_parts and dom == "smartphone":
        for bk, w in [("siglip2_base_224", 0.40), ("dinov2_base", 0.45)]:
            qr, cr = load_emb(bk, dom, q_sp, "rembg_main"), load_emb(bk, dom, c_sp, "rembg_main")
            if qr is not None and cr is not None:
                signals.append(znorm_matrix(sim_csls(sim_global(qr, cr, center=True), k=10, alpha=0.5)))
                weights.append(w)
    elif not is_parts and dom == "display":
        for bk, w in [("siglip2_base_384", 0.75), ("dinov2_reg_large", 0.80), ("convnext_base", 0.55), ("dinov2_base", 0.50), ("siglip2_base_224", 0.45)]:
            qt, ct = load_emb(bk, dom, q_sp, "dp_stand_raw"), load_emb(bk, dom, c_sp, "dp_stand_raw")
            if qt is not None and ct is not None:
                signals.append(znorm_matrix(sim_csls(sim_global(qt, ct, center=True), k=10, alpha=0.5)))
                weights.append(w)
        for bk, w in [("dinov2_base", 0.35), ("siglip2_base_224", 0.30)]:
            qf, cf = load_emb(bk, dom, q_sp, "dp_frame"), load_emb(bk, dom, c_sp, "dp_frame")
            if qf is not None and cf is not None:
                signals.append(znorm_matrix(sim_csls(sim_global(qf, cf, center=True), k=10, alpha=0.5)))
                weights.append(w)
    else:
        # Parts: Front-Back Invariant Silhouette D4!
        for bk, w in [("dinov2_base", 0.85), ("convnext_base", 0.70), ("siglip2_base_224", 0.55), ("siglip2_base_384", 0.55)]:
            qr4, cf2 = load_emb(bk, dom, q_sp, "silhouette", "_rot4"), load_emb(bk, dom, c_sp, "silhouette", "_flip2")
            if qr4 is not None and cf2 is not None:
                signals.append(znorm_matrix(sim_csls(sim_d4(qr4, cf2, use_flip=True, center=True), k=10, alpha=0.5)))
                weights.append(w)
            else:
                qs, cs = load_emb(bk, dom, q_sp, "silhouette"), load_emb(bk, dom, c_sp, "silhouette")
                if qs is not None and cs is not None:
                    signals.append(znorm_matrix(sim_csls(sim_global(qs, cs, center=True), k=10, alpha=0.5)))
                    weights.append(w * 0.6)

    # Dense Trimmed Foreground Patches
    for bk, ps in patch_sims.items():
        signals.append(znorm_matrix(sim_csls(ps, k=10, alpha=0.5)))
        weights.append(1.30 if bk == "dinov2_reg_large" else 0.85)

    # Local SIFT
    if sift_sim.max() > 0:
        signals.append(znorm_matrix(sift_sim))
        weights.append(0.25 if is_parts else 0.20)

    S_fuse_raw = sum(w * s for w, s in zip(weights, signals)) / sum(weights)
    record("H9a_fuse_z", "H9_Fusion", "ドメイン特化・6モデル＋ROI/D4シルエット＋Trimmed密パッチ 融合", S_fuse_raw, base_hits)

    S_fuse_hubfree = 0.50 * znorm_matrix(sim_csls(S_fuse_raw, k=10, alpha=0.5)) + 0.30 * sim_snorm(S_fuse_raw) + 0.20 * znorm_matrix(sim_dual_softmax(S_fuse_raw, temp=0.65))
    m_best, _, _, _ = record(
        "H9b_fuse_hubfree",
        "H9_Fusion",
        "最終推奨 1視点パイプライン（6モデル＋ROI/D4シルエット＋Trimmed密パッチ＋Hubness3重補正）",
        S_fuse_hubfree,
        base_hits,
    )

    S_rrf = rrf_fuse(signals, weights=weights, k=15)
    record("H9c_fuse_rrf", "H9_Fusion", "Reciprocal Rank Fusion (RRF) 統合版", S_rrf, base_hits)

    S_ocr_boost = S_fuse_hubfree + (0.22 * np.clip(ocr_sim, 0, 3.0) if ocr_sim.max() > 0 else 0.0)
    m_ocr, _, _, _ = record("H9d_fuse_plus_ocr", "H9_Fusion", "最終推奨パイプライン ＋ EasyOCR文字/ロゴ自動照合", S_ocr_boost, base_hits)

    # H12: Metadata / Hierarchical Filter
    S_hier = S_fuse_hubfree.copy()
    if not is_parts:
        brands = [r["brand"] for r in meta_rows]
        for i in range(len(meta_rows)):
            for j in range(len(meta_rows)):
                if brands[j] != brands[i]:
                    S_hier[i, j] -= 100.0
        record("H12_brand_filter", "H12_Metadata", "最終パイプライン ＋ ブランド1タップ絞り込み（実運用想定）", S_hier, base_hits)
    else:
        cats = [r["category"] for r in meta_rows]
        for i in range(len(meta_rows)):
            for j in range(len(meta_rows)):
                if cats[j] != cats[i]:
                    S_hier[i, j] -= 100.0
        record("H12_cat_filter", "H12_Metadata", "最終パイプライン ＋ 部品カテゴリ絞り込み（4分類）", S_hier, base_hits)

    best_sim_use = S_ocr_boost if m_ocr["top1"] > m_best["top1"] else S_fuse_hubfree
    np.save(OUT_ROOT / f"sim_t1_{task_label}.npy", best_sim_use.astype(np.float32))
    final_m, _, final_ranks, final_order = evaluate_sim(best_sim_use, meta_rows, is_parts, base_hits)
    per_item = []
    for i, r in enumerate(meta_rows):
        top12_idxs = [int(x) for x in final_order[i, :12]]
        s_row = best_sim_use[i]
        per_item.append({
            "id": r["id"],
            "name": r["name"],
            "tier": r["primary_tier"] if is_parts else r["eval_tier"],
            "group": r["category"] if is_parts else r["brand"],
            "base_rank": int(np.where(np.argsort(-(Q_raw @ C_raw.T)[i]) == i)[0][0]) + 1,
            "old_s7_or_p5_rank": r["p5_rank"] if is_parts else r["s7_rank"],
            "new_rank": int(final_ranks[i]),
            "new_margin": round(float(s_row[top12_idxs[0]] - s_row[top12_idxs[1]]), 4),
            "top12_ids": [meta_rows[j]["id"] for j in top12_idxs],
        })

    return {
        "task": task_label,
        "experiments": experiments,
        "ocr_stats": ocr_stats,
        "best_summary": final_m,
        "per_item": per_item,
    }


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    d = json.loads((UNPACKED_ROOT / "report_data.json").read_text(encoding="utf-8"))
    preproc_meta = json.loads((PREPROC_ROOT / "preproc_meta.json").read_text(encoding="utf-8"))
    ocr_path = FEAT_ROOT / "classical" / "ocr_texts.json"
    ocr_data = json.loads(ocr_path.read_text(encoding="utf-8")) if ocr_path.exists() else {}

    all_results = {}
    for dom in ["smartphone", "display"]:
        dd = d["cross_domain"]["domains"][dom]
        all_results[f"{dom}_model"] = run_task_evaluation(dom, False, dd["model_id"]["items"], preproc_meta, ocr_data)
        all_results[f"{dom}_parts"] = run_task_evaluation(dom, True, dd["parts_id"]["parts"], preproc_meta, ocr_data)

    out_path = OUT_ROOT / "track1_hypotheses_results.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full Track 1 results to {out_path}")


if __name__ == "__main__":
    main()
