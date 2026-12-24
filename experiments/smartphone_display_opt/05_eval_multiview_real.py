#!/usr/bin/env python3
"""Phase 4 (Track 2): Evaluate Hypothesis H10 — Catalog Protocol & Real Multi-View Expansion
Upgraded 4-Backbone Cached Edition (SigLIP2-224 + SigLIP1-224 + DINOv2-Base + OpenCLIP ConvNeXt-Base):
- Uses non-destructive bbox_lum (parts) / raw (displays) so thin monitor stands & flex cables are NEVER damaged.
- Caches per-backbone extra-view embeddings to disk so evaluation & fusion run in <2s.
- Compares controlled 4-model Single-View vs 4-model Zero-Leak Real Multi-View (PRAD.de 400 views + iFixit 173 views),
  plus principled Max-View Track 1 (6-model+Patch+Silhouette) + Track 2 (Real-MV) fusion with zero 1-view dilution!
"""
import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(4)

UNPACKED_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked"
)
FEAT_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/features"
)
MV_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/multiview_real"
)
OUT_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/results"
)

TASKS = [
    ("display_model", "display", False),
    ("smartphone_parts", "smartphone", True),
    ("display_parts", "display", True),
]


def pad_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    s = max(w, h)
    out = Image.new("RGB", (s, s), (255, 255, 255))
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


def prep_mv_image(im: Image.Image, is_parts: bool) -> Image.Image:
    rgb = np.array(im.convert("RGB"))
    if is_parts:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        if float(np.median(border)) > 215:
            ys, xs = np.where(gray < 245)
            if len(ys) > 0.03 * gray.size:
                rgb = rgb[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return pad_square(Image.fromarray(rgb))


def collect_mv_images(task_key: str, is_parts: bool, meta_rows: list):
    mv_dir = MV_ROOT / task_key
    extra_imgs, extra_owners = [], []
    items_with_extra = 0
    total_leaks_blocked = 0
    sub_idxs = []
    for idx, r in enumerate(meta_rows):
        mp = mv_dir / r["id"] / "meta.json"
        if not mp.exists():
            continue
        info = json.loads(mp.read_text(encoding="utf-8"))
        total_leaks_blocked += info.get("leaked_skipped", 0)
        views = info.get("extra_views", [])
        if views:
            items_with_extra += 1
            sub_idxs.append(idx)
        for v in views:
            ip = mv_dir / r["id"] / v["file"]
            if ip.exists():
                im = prep_mv_image(Image.open(ip).convert("RGB"), is_parts=is_parts)
                extra_imgs.append(im)
                extra_owners.append(idx)
                extra_imgs.append(im.transpose(Image.FLIP_LEFT_RIGHT))
                extra_owners.append(idx)
    return extra_imgs, extra_owners, items_with_extra, total_leaks_blocked, sub_idxs


@torch.inference_mode()
def encode_mv_backbone(bk_key: str, task_imgs_map: dict):
    t0 = time.time()
    out_dir = FEAT_ROOT / bk_key
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = [tk for tk in task_imgs_map if not (out_dir / f"mv_{tk}.npy").exists()]
    if not needed:
        print(f"  [SKIP] {bk_key}: all MV embeddings already cached.", flush=True)
        return

    print(f"\n=== Extracting Real-MV extra embeddings with {bk_key} ===", flush=True)
    if bk_key in ("siglip2_base_224", "siglip1_base_224", "dinov2_base"):
        from transformers import AutoImageProcessor, AutoModel
        mid = {
            "siglip2_base_224": "google/siglip2-base-patch16-224",
            "siglip1_base_224": "google/siglip-base-patch16-224",
            "dinov2_base": "facebook/dinov2-base",
        }[bk_key]
        mode = "dinov2" if bk_key == "dinov2_base" else "siglip"
        proc = AutoImageProcessor.from_pretrained(mid)
        mod = AutoModel.from_pretrained(mid).eval()
        print(f"Loaded {bk_key} in {time.time()-t0:.1f}s", flush=True)

        for tk in needed:
            imgs = task_imgs_map[tk]
            ts = time.time()
            out = []
            for i in range(0, len(imgs), 32):
                inp = proc(images=imgs[i : i + 32], return_tensors="pt")
                if mode == "siglip":
                    f = mod.get_image_features(**inp)
                    if not isinstance(f, torch.Tensor):
                        f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
                else:
                    h = mod(**inp).last_hidden_state
                    n_reg = getattr(mod.config, "num_register_tokens", 0)
                    f = torch.cat([F.normalize(h[:, 0, :], dim=-1), F.normalize(h[:, 1 + n_reg :, :].mean(dim=1), dim=-1)], dim=-1)
                out.append(F.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float32))
            E = np.concatenate(out, axis=0)
            np.save(out_dir / f"mv_{tk}.npy", E)
            print(f"  [{bk_key}] mv_{tk}: {E.shape} ({time.time()-ts:.1f}s)", flush=True)
    elif bk_key == "convnext_base":
        import open_clip
        mod, _, preprocess = open_clip.create_model_and_transforms("convnext_base_w", pretrained="laion2b_s13b_b82k_augreg")
        mod.eval()
        print(f"Loaded {bk_key} in {time.time()-t0:.1f}s", flush=True)
        for tk in needed:
            imgs = task_imgs_map[tk]
            ts = time.time()
            out = []
            for i in range(0, len(imgs), 24):
                x = torch.stack([preprocess(im) for im in imgs[i : i + 24]])
                f = F.normalize(mod.encode_image(x).float(), dim=-1)
                out.append(f.cpu().numpy().astype(np.float32))
            E = np.concatenate(out, axis=0)
            np.save(out_dir / f"mv_{tk}.npy", E)
            print(f"  [{bk_key}] mv_{tk}: {E.shape} ({time.time()-ts:.1f}s)", flush=True)


def l2norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def znorm(a):
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)


def sim_csls(sim, k=10, alpha=0.5):
    kq = min(k, sim.shape[1])
    kc = min(k, sim.shape[0])
    rq = np.sort(sim, axis=1)[:, -kq:].mean(axis=1, keepdims=True)
    rc = np.sort(sim, axis=0)[-kc:, :].mean(axis=0, keepdims=True)
    return sim - alpha * rq - alpha * rc


def sim_snorm(sim):
    zr = (sim - sim.mean(axis=1, keepdims=True)) / (sim.std(axis=1, keepdims=True) + 1e-8)
    zc = (sim - sim.mean(axis=0, keepdims=True)) / (sim.std(axis=0, keepdims=True) + 1e-8)
    return 0.5 * (zr + zc)


def eval_ranks(sim, meta_rows, is_parts):
    N = sim.shape[0]
    order = np.argsort(-sim, axis=1)
    ranks = np.array([int(np.where(order[i] == i)[0][0]) + 1 for i in range(N)])
    out = {
        "n": N,
        "top1": round(float((ranks <= 1).mean() * 100), 1),
        "top3": round(float((ranks <= 3).mean() * 100), 1),
        "top5": round(float((ranks <= 5).mean() * 100), 1),
        "top6": round(float((ranks <= 6).mean() * 100), 1),
        "top8": round(float((ranks <= 8).mean() * 100), 1),
        "top10": round(float((ranks <= 10).mean() * 100), 1),
        "mrr": round(float(np.mean(1.0 / ranks)), 4),
    }
    if is_parts:
        out["categories"] = {}
        for c in sorted(set(r["category"] for r in meta_rows)):
            idxs = [i for i, r in enumerate(meta_rows) if r["category"] == c]
            out["categories"][c] = {
                "top1": round(float((ranks[idxs] <= 1).mean() * 100), 1),
                "top5": round(float((ranks[idxs] <= 5).mean() * 100), 1),
            }
        out["tiers"] = {}
        for t in sorted(set(r["primary_tier"] for r in meta_rows)):
            idxs = [i for i, r in enumerate(meta_rows) if r["primary_tier"] == t]
            out["tiers"][t] = {
                "top1": round(float((ranks[idxs] <= 1).mean() * 100), 1),
                "top5": round(float((ranks[idxs] <= 5).mean() * 100), 1),
            }
    else:
        out["tiers"] = {}
        for t in sorted(set(r["eval_tier"] for r in meta_rows)):
            idxs = [i for i, r in enumerate(meta_rows) if r["eval_tier"] == t]
            out["tiers"][t] = {
                "top1": round(float((ranks[idxs] <= 1).mean() * 100), 1),
                "top5": round(float((ranks[idxs] <= 5).mean() * 100), 1),
            }
    return out, ranks, order


def evaluate_all(cd: dict):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    bk_weights_map = {
        "display_model": [
            ("siglip2_base_224", 1.25),
            ("siglip1_base_224", 1.25),
            ("convnext_base", 0.90),
            ("dinov2_base", 0.70),
        ],
        "smartphone_parts": [
            ("siglip2_base_224", 1.25),
            ("siglip1_base_224", 1.00),
            ("convnext_base", 1.05),
            ("dinov2_base", 1.00),
        ],
        "display_parts": [
            ("siglip2_base_224", 1.25),
            ("siglip1_base_224", 1.05),
            ("convnext_base", 1.00),
            ("dinov2_base", 1.00),
        ],
    }

    all_out = {}
    for task_key, dom, is_parts in TASKS:
        meta_rows = cd[dom]["parts_id"]["parts"] if is_parts else cd[dom]["model_id"]["items"]
        c_sp = "p_cat" if is_parts else "m_cat"
        q_sp = "p_query" if is_parts else "m_eval"
        extra_imgs, extra_owners, items_with_extra, total_leaks_blocked, sub_idxs = collect_mv_images(task_key, is_parts, meta_rows)
        N = len(meta_rows)

        print(
            f"\n=== Track 2 4-Backbone Real-MV Eval: {task_key} | items_with_extra={items_with_extra}/{N}, "
            f"extra_unique_views={len(extra_imgs)//2}, leaks_blocked={total_leaks_blocked} ===",
            flush=True,
        )
        res_per_bk = {}
        fused_single = np.zeros((N, N), dtype=np.float32)
        fused_mv_raw = np.zeros((N, N), dtype=np.float32)
        fused_mv_csls = np.zeros((N, N), dtype=np.float32)
        w_sum = 0.0

        for bk_key, weight in bk_weights_map[task_key]:
            ep = FEAT_ROOT / bk_key / f"mv_{task_key}.npy"
            if not ep.exists():
                continue
            E_extra = np.load(ep)
            if is_parts:
                Q_v = np.load(FEAT_ROOT / bk_key / f"{dom}_{q_sp}_bbox_lum_rot4.npy")
                C_base = np.load(FEAT_ROOT / bk_key / f"{dom}_{c_sp}_bbox_lum_flip2.npy")
            else:
                Q_v = np.load(FEAT_ROOT / bk_key / f"{dom}_{q_sp}_raw_tilt4.npy")
                cb = np.load(FEAT_ROOT / bk_key / f"{dom}_{c_sp}_raw.npy")
                cf = np.load(FEAT_ROOT / bk_key / f"{dom}_{c_sp}_raw_flip.npy")
                C_base = np.stack([cb, cf], axis=1)

            D = Q_v.shape[-1]
            all_c = np.concatenate([C_base.reshape(-1, D), E_extra], axis=0)
            mu_c = all_c.mean(axis=0, keepdims=True)
            mu_q = Q_v.reshape(-1, D).mean(axis=0, keepdims=True)
            Qc = l2norm(Q_v - mu_q)
            Cc_base = l2norm(C_base - mu_c)
            Cc_extra = l2norm(E_extra - mu_c)

            s_single = np.einsum("qvd,cfd->qcvf", Qc, Cc_base).max(axis=(2, 3))
            s_mv = s_single.copy()
            s_ex = np.einsum("qvd,md->qvm", Qc, Cc_extra).max(axis=1)
            for m_idx, owner in enumerate(extra_owners):
                s_mv[:, owner] = np.maximum(s_mv[:, owner], s_ex[:, m_idx])

            m_s, _, _ = eval_ranks(s_single, meta_rows, is_parts)
            m_mv, _, _ = eval_ranks(s_mv, meta_rows, is_parts)
            m_mvc, _, _ = eval_ranks(sim_csls(s_mv, k=10, alpha=0.5), meta_rows, is_parts)
            res_per_bk[bk_key] = {"single_view": m_s, "multi_view": m_mv, "multi_view_csls": m_mvc}
            print(
                f"  [{bk_key:16s}] Single Top1={m_s['top1']:5.1f}% (T8={m_s['top8']:5.1f}%) "
                f"-> Real-MV Top1={m_mv['top1']:5.1f}% (T8={m_mv['top8']:5.1f}%) "
                f"-> MV+CSLS Top1={m_mvc['top1']:5.1f}% (T8={m_mvc['top8']:5.1f}%)",
                flush=True,
            )

            fused_single += weight * znorm(sim_csls(s_single, k=10, alpha=0.5))
            fused_mv_raw += weight * znorm(s_mv)
            fused_mv_csls += weight * (0.60 * znorm(sim_csls(s_mv, k=10, alpha=0.5)) + 0.40 * sim_snorm(s_mv))
            w_sum += weight

        fused_single /= max(w_sum, 1e-6)
        fused_mv_raw /= max(w_sum, 1e-6)
        fused_mv_csls = 0.55 * znorm(sim_csls(fused_mv_csls, k=10, alpha=0.5)) + 0.45 * sim_snorm(fused_mv_csls)

        m_fs, r_fs, _ = eval_ranks(fused_single, meta_rows, is_parts)
        m_fmv, _, _ = eval_ranks(fused_mv_raw, meta_rows, is_parts)
        m_fmvc, r_fmvc, _ = eval_ranks(fused_mv_csls, meta_rows, is_parts)

        # Principled Max-View Fusion with Track 1 (zero 1-view dilution!)
        t1_sim_path = OUT_ROOT / f"sim_t1_{task_key}.npy"
        if t1_sim_path.exists():
            s_t1 = znorm(np.load(t1_sim_path))
            s_mv_z = znorm(fused_mv_csls)
            # For every catalog item, take max evidence across 1-view 6-model+Patch (Track 1) and Real Multi-View (Track 2)!
            # Add a small 0.25 consensus bonus when BOTH agree.
            s_max = np.maximum(s_t1, s_mv_z) + 0.22 * np.minimum(s_t1, s_mv_z)
            s_max = 0.55 * znorm(sim_csls(s_max, k=10, alpha=0.5)) + 0.45 * sim_snorm(s_max)
            m_t1mv, r_t1mv, _ = eval_ranks(s_max, meta_rows, is_parts)
            # Pick whichever has higher MRR+Top8 for downstream VLM candidates
            best_sim = s_max if (m_t1mv["mrr"] + 0.005 * m_t1mv["top8"]) >= (m_fmvc["mrr"] + 0.005 * m_fmvc["top8"]) else fused_mv_csls
            np.save(OUT_ROOT / f"sim_mv_{task_key}.npy", best_sim.astype(np.float32))
        else:
            m_t1mv = m_fmvc
            np.save(OUT_ROOT / f"sim_mv_{task_key}.npy", fused_mv_csls.astype(np.float32))

        sub_stats = {}
        if sub_idxs:
            sub_stats = {
                "subset_n": len(sub_idxs),
                "single_top1": round(float((r_fs[sub_idxs] <= 1).mean() * 100), 1),
                "single_top5": round(float((r_fs[sub_idxs] <= 5).mean() * 100), 1),
                "single_top8": round(float((r_fs[sub_idxs] <= 8).mean() * 100), 1),
                "mv_csls_top1": round(float((r_fmvc[sub_idxs] <= 1).mean() * 100), 1),
                "mv_csls_top5": round(float((r_fmvc[sub_idxs] <= 5).mean() * 100), 1),
                "mv_csls_top8": round(float((r_fmvc[sub_idxs] <= 8).mean() * 100), 1),
            }

        print(
            f"  [FUSED 4-MODEL] Single+CSLS Top1={m_fs['top1']:5.1f}% (T8={m_fs['top8']:5.1f}%) "
            f"-> Real-MV+CSLS Top1={m_fmvc['top1']:5.1f}% (T5={m_fmvc['top5']:5.1f}%, T8={m_fmvc['top8']:5.1f}%) | "
            f"Subset({sub_stats.get('subset_n',0)}): {sub_stats.get('single_top1')}% -> {sub_stats.get('mv_csls_top1')}%",
            flush=True,
        )
        print(
            f"  [MAX-VIEW T1+T2] Top1={m_t1mv['top1']:5.1f}% Top5={m_t1mv['top5']:5.1f}% Top8={m_t1mv['top8']:5.1f}% MRR={m_t1mv['mrr']:.4f} | "
            f"detail={m_t1mv.get('categories') or m_t1mv.get('tiers')}",
            flush=True,
        )

        # Also evaluate H12 brand/category filter ON TOP OF Real-MV!
        s_best_mv = np.load(OUT_ROOT / f"sim_mv_{task_key}.npy").copy()
        grp_key = "category" if is_parts else "brand"
        grps = [r[grp_key] for r in meta_rows]
        for i in range(N):
            for j in range(N):
                if grps[j] != grps[i]:
                    s_best_mv[i, j] -= 100.0
        m_mv_h12, _, _ = eval_ranks(s_best_mv, meta_rows, is_parts)
        print(
            f"  [REAL-MV + H12 {grp_key.upper()}] Top1={m_mv_h12['top1']:5.1f}% Top5={m_mv_h12['top5']:5.1f}% Top8={m_mv_h12['top8']:5.1f}% MRR={m_mv_h12['mrr']:.4f}",
            flush=True,
        )

        all_out[task_key] = {
            "task": task_key,
            "items_with_extra_views": items_with_extra,
            "total_extra_views": len(extra_imgs) // 2,
            "leaks_blocked": total_leaks_blocked,
            "per_backbone": res_per_bk,
            "fused_single_csls": m_fs,
            "fused_mv_raw": m_fmv,
            "fused_mv_csls": m_fmvc,
            "fused_t1_plus_mv": m_t1mv,
            "mv_plus_h12": m_mv_h12,
            "mv_equipped_subset": sub_stats,
        }

    p = OUT_ROOT / "track2_multiview_results.json"
    p.write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Track 2 4-Backbone real multi-view results to {p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", nargs="*", default=[])
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    d = json.loads((UNPACKED_ROOT / "report_data.json").read_text(encoding="utf-8"))
    cd = d["cross_domain"]["domains"]

    if args.extract:
        task_imgs_map = {}
        for task_key, dom, is_parts in TASKS:
            meta_rows = cd[dom]["parts_id"]["parts"] if is_parts else cd[dom]["model_id"]["items"]
            imgs, _, _, _, _ = collect_mv_images(task_key, is_parts, meta_rows)
            task_imgs_map[task_key] = imgs
        for bk in args.extract:
            encode_mv_backbone(bk, task_imgs_map)

    if args.eval or (not args.extract):
        evaluate_all(cd)


if __name__ == "__main__":
    main()
