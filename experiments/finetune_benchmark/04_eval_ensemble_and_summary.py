#!/usr/bin/env python3
"""
Step 4: Comprehensive evaluation across Pretrained (1-view & 3-view) vs
Fine-Tuned (Disjoint-Kit & In-Catalog) DINOv2 and SigLIP models, plus
multi-model fusion (SigLIP2 + DINOv2), Open-Set Unknown AUROC, and exact McNemar tests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_utils import (
    VisionEmbedder,
    extract_embeddings,
    evaluate_retrieval,
    evaluate_open_set,
    l2_norm,
    load_eval_metadata,
    load_official_eval_images,
    load_3view_catalog_images,
    make_processor,
    mcnemar_exact,
)

torch.set_num_threads(4)

EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"
BASE_EMB_DIR = Path("/home/antigravity/ft_data/baseline_embs")
FT_EMB_DIR = Path("/home/antigravity/ft_data/ft_embs")

MODEL_REGISTRY = {
    "dinov2_base": ("facebook/dinov2-base", "dinov2"),
    "siglip2_b224": ("google/siglip2-base-patch16-224", "siglip"),
    "siglip2_b384": ("google/siglip2-base-patch16-384", "siglip"),
    "siglip1_b384": ("google/siglip-base-patch16-384", "siglip"),
}


def sim_1v(pack):
    return pack["q"] @ pack["c1"].T, pack["u"] @ pack["c1"].T


def sim_3v(pack):
    c_proto = l2_norm((pack["c1"] + pack["c2"] + pack["c3"]) / 3.0)
    sk = 0.55 * (pack["q"] @ c_proto.T) + 0.45 * np.maximum(
        np.maximum(pack["q"] @ pack["c1"].T, pack["q"] @ pack["c2"].T), pack["q"] @ pack["c3"].T
    )
    su = 0.55 * (pack["u"] @ c_proto.T) + 0.45 * np.maximum(
        np.maximum(pack["u"] @ pack["c1"].T, pack["u"] @ pack["c2"].T), pack["u"] @ pack["c3"].T
    )
    return sk, su


def ensure_pretrained_3v(model_keys: list[str], cat_meta, unk_meta):
    """Compute and cache pretrained 3-view embeddings (c1, c2, c3, q, u) so 3-view comparison is 100% fair."""
    cat_imgs, eval_imgs, unk_imgs = load_official_eval_images(cat_meta, unk_meta)
    v1_imgs, v2_imgs, v3_imgs = load_3view_catalog_images(cat_meta)
    packs = {}
    for k in model_keys:
        p3 = BASE_EMB_DIR / f"{k}_3v.npz"
        if p3.exists():
            z = np.load(p3)
            packs[k] = {f: z[f] for f in z.files}
            continue
        p1 = BASE_EMB_DIR / f"{k}_1v.npz"
        hf_id, fam = MODEL_REGISTRY[k]
        proc = make_processor(hf_id, fam)
        model = VisionEmbedder(hf_id, fam, use_lora=False)
        if p1.exists():
            z1 = np.load(p1)
            c1, q, u = z1["c"], z1["q"], z1["u"]
        else:
            c1 = extract_embeddings(model, proc, cat_imgs, batch_size=16)
            q = extract_embeddings(model, proc, eval_imgs, batch_size=16)
            u = extract_embeddings(model, proc, unk_imgs, batch_size=16)
        c2 = extract_embeddings(model, proc, v2_imgs, batch_size=16)
        c3 = extract_embeddings(model, proc, v3_imgs, batch_size=16)
        np.savez_compressed(p3, c1=c1, c2=c2, c3=c3, q=q, u=u)
        packs[k] = {"c1": c1, "c2": c2, "c3": c3, "q": q, "u": u}
        del model
    return packs


def pack_from_npz(path: Path) -> dict:
    z = np.load(path)
    return {f: z[f] for f in z.files}


def main():
    cat_meta, unk_meta = load_eval_metadata()

    # Discover which FT models exist
    ft_files = sorted(FT_EMB_DIR.glob("*.npz"))
    ft_packs = {p.stem: pack_from_npz(p) for p in ft_files}
    trained_models = sorted({stem.split("__")[0] for stem in ft_packs})
    print("Found FT runs:", list(ft_packs.keys()))

    # Ensure pretrained 3-view packs for all relevant models
    all_base_keys = sorted(set(trained_models) | {"dinov2_base", "siglip2_b224", "siglip2_b384"})
    base_packs = ensure_pretrained_3v(all_base_keys, cat_meta, unk_meta)

    summary_rows = []

    def record(label: str, group: str, sk: np.ndarray, su: np.ndarray, ref_hits: list[int] | None = None):
        ret = evaluate_retrieval(sk, cat_meta, label)
        oset = evaluate_open_set(sk, su)
        mc = mcnemar_exact(ref_hits, ret["hits1"]) if ref_hits is not None else None
        row = {
            "label": label,
            "group": group,
            "top1": ret["top1"],
            "top3": ret["top3"],
            "top5": ret["top5"],
            "mrr": ret["mrr"],
            "hard_group_top1": ret["hard_group_top1"],
            "unique_top1": ret["unique_top1"],
            "same_ms_wrong_grade": ret["same_ms_wrong_grade"],
            "T1": ret["tiers"]["T1_pose"]["top1"],
            "T2": ret["tiers"]["T2_closeup"]["top1"],
            "T3": ret["tiers"]["T3_wild_bg"]["top1"],
            "T4": ret["tiers"]["T4_hard_deg"]["top1"],
            "unk_auroc_top1": oset["raw_top1"]["auroc"],
            "unk_auroc_comb": oset["combined_conf"]["auroc"],
            "mcnemar_vs_ref": mc,
            "hits1": ret["hits1"],
        }
        summary_rows.append(row)
        mc_str = f" (Δ={mc['net']:+d}, +{mc['rescued']}/-{mc['regressed']}, p={mc['p_value']:.4f})" if mc else ""
        print(
            f"{label:38s} | T1={row['top1']:5.1f} T3={row['top3']:5.1f} T5={row['top5']:5.1f} MRR={row['mrr']:.4f} | "
            f"Hard={row['hard_group_top1']:4.1f} Uniq={row['unique_top1']:4.1f} | "
            f"T1-4={row['T1']:3.0f}/{row['T2']:3.0f}/{row['T3']:3.0f}/{row['T4']:3.0f} | "
            f"AUC={row['unk_auroc_top1']:.3f}/{row['unk_auroc_comb']:.3f}{mc_str}"
        )
        return row

    print("\n=== 1-View & 3-View Single-Model Comparison ===")
    base_hits_1v = {}
    base_hits_3v = {}
    for m in all_base_keys:
        sk1, su1 = sim_1v(base_packs[m])
        r1 = record(f"{m} [Pretrained 1v]", f"single_{m}", sk1, su1)
        base_hits_1v[m] = r1["hits1"]
        sk3, su3 = sim_3v(base_packs[m])
        r3 = record(f"{m} [Pretrained 3v]", f"single_{m}", sk3, su3, ref_hits=r1["hits1"])
        base_hits_3v[m] = r3["hits1"]

        for track in ["disjoint", "incatalog"]:
            run_id = f"{m}__{track}"
            if run_id in ft_packs:
                fk1, fu1 = sim_1v(ft_packs[run_id])
                record(f"{m} [FT-{track} 1v]", f"single_{m}", fk1, fu1, ref_hits=base_hits_1v[m])
                fk3, fu3 = sim_3v(ft_packs[run_id])
                record(f"{m} [FT-{track} 3v]", f"single_{m}", fk3, fu3, ref_hits=base_hits_3v[m])

    print("\n=== Multi-Model Ensembles (SigLIP + DINOv2) ===")
    def znorm(sk, su):
        mu = sk.mean()
        sd = max(sk.std(), 1e-6)
        return (sk - mu) / sd, (su - mu) / sd

    # Compare Pretrained Fusion vs FT Fusion (for both siglip2_b224 and siglip2_b384 if present)
    for sig_key in ["siglip2_b384", "siglip2_b224"]:
        if sig_key not in base_packs or "dinov2_base" not in base_packs:
            continue
        # Pretrained 1v & 3v fusion (50/50 z-scored or raw cosine)
        s1k, s1u = sim_1v(base_packs[sig_key])
        d1k, d1u = sim_1v(base_packs["dinov2_base"])
        r_pre1 = record(f"Pretrained {sig_key}+DINOv2 (1v)", "ensemble", 0.65 * s1k + 0.35 * d1k, 0.65 * s1u + 0.35 * d1u, ref_hits=base_hits_1v[sig_key])

        s3k, s3u = sim_3v(base_packs[sig_key])
        d3k, d3u = sim_3v(base_packs["dinov2_base"])
        r_pre3 = record(f"Pretrained {sig_key}+DINOv2 (3v)", "ensemble", 0.65 * s3k + 0.35 * d3k, 0.65 * s3u + 0.35 * d3u, ref_hits=base_hits_3v[sig_key])

        for track in ["disjoint", "incatalog"]:
            sk_id = f"{sig_key}__{track}"
            dk_id = f"dinov2_base__{track}"
            if sk_id in ft_packs and dk_id in ft_packs:
                fs1k, fs1u = sim_1v(ft_packs[sk_id])
                fd1k, fd1u = sim_1v(ft_packs[dk_id])
                record(f"FT-{track} {sig_key}+DINOv2 (1v)", "ensemble", 0.55 * fs1k + 0.45 * fd1k, 0.55 * fs1u + 0.45 * fd1u, ref_hits=r_pre1["hits1"])
                fs3k, fs3u = sim_3v(ft_packs[sk_id])
                fd3k, fd3u = sim_3v(ft_packs[dk_id])
                record(f"FT-{track} {sig_key}+DINOv2 (3v)", "ensemble", 0.55 * fs3k + 0.45 * fd3k, 0.55 * fs3u + 0.45 * fd3u, ref_hits=r_pre3["hits1"])

    # Also evaluate 3-model FT ensemble if both siglip2_b384, siglip2_b224, dinov2_base exist
    for track in ["disjoint", "incatalog"]:
        keys_3 = [f"{k}__{track}" for k in ["siglip2_b384", "siglip2_b224", "dinov2_base"]]
        if all(k in ft_packs for k in keys_3):
            sk1_all = sum(sim_1v(ft_packs[k])[0] * w for k, w in zip(keys_3, [0.45, 0.25, 0.30]))
            su1_all = sum(sim_1v(ft_packs[k])[1] * w for k, w in zip(keys_3, [0.45, 0.25, 0.30]))
            record(f"FT-{track} 3-Model Ensemble (1v)", "ensemble", sk1_all, su1_all, ref_hits=base_hits_1v["siglip2_b384"])
            sk3_all = sum(sim_3v(ft_packs[k])[0] * w for k, w in zip(keys_3, [0.45, 0.25, 0.30]))
            su3_all = sum(sim_3v(ft_packs[k])[1] * w for k, w in zip(keys_3, [0.45, 0.25, 0.30]))
            record(f"FT-{track} 3-Model Ensemble (3v)", "ensemble", sk3_all, su3_all, ref_hits=base_hits_3v["siglip2_b384"])

    # Strip hits1 vector from compact summary table, keep full copy too
    out_file = RES_DIR / "final_comparison_summary.json"
    out_file.write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2))
    print(f"\nSaved full comparison summary to {out_file}")


if __name__ == "__main__":
    main()
