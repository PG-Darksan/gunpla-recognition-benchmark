#!/usr/bin/env python3
"""
Standalone evaluator for a saved LoRA adapter checkpoint (splits heavy 384px
inference from training so each command stays well within execution limits).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel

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
CKPT_DIR = Path("/home/antigravity/ft_data/checkpoints")
EMB_DIR = Path("/home/antigravity/ft_data/ft_embs")

MODEL_REGISTRY = {
    "dinov2_base": ("facebook/dinov2-base", "dinov2"),
    "siglip2_b224": ("google/siglip2-base-patch16-224", "siglip"),
    "siglip2_b384": ("google/siglip2-base-patch16-384", "siglip"),
    "siglip1_b384": ("google/siglip-base-patch16-384", "siglip"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--track", required=True, choices=["disjoint", "incatalog"])
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()

    hf_id, fam = MODEL_REGISTRY[args.model]
    run_id = f"{args.model}__{args.track}"
    adapter_dir = CKPT_DIR / run_id
    assert adapter_dir.exists(), f"Missing adapter at {adapter_dir}"

    print(f"=== Evaluating saved LoRA adapter: {run_id} ({hf_id}) ===", flush=True)
    proc = make_processor(hf_id, fam)
    wrapper = VisionEmbedder(hf_id, fam, use_lora=False)
    wrapper.backbone = PeftModel.from_pretrained(wrapper.backbone, adapter_dir)
    # Load any extra trainable layernorm/head weights if saved
    extra_pt = adapter_dir / "extra_trainable.pt"
    if extra_pt.exists():
        extra_sd = torch.load(extra_pt, map_location="cpu")
        wrapper.load_state_dict(extra_sd, strict=False)
        print(f"  Loaded {len(extra_sd)} extra head/LN tensors.", flush=True)
    wrapper.eval()

    cat_meta, unk_meta = load_eval_metadata()
    cat_imgs, eval_imgs, unk_imgs = load_official_eval_images(cat_meta, unk_meta)
    v1_imgs, v2_imgs, v3_imgs = load_3view_catalog_images(cat_meta)

    t0 = time.time()
    c1 = extract_embeddings(wrapper, proc, cat_imgs, batch_size=args.batch_size)
    q = extract_embeddings(wrapper, proc, eval_imgs, batch_size=args.batch_size)
    u = extract_embeddings(wrapper, proc, unk_imgs, batch_size=args.batch_size)
    c2 = extract_embeddings(wrapper, proc, v2_imgs, batch_size=args.batch_size)
    c3 = extract_embeddings(wrapper, proc, v3_imgs, batch_size=args.batch_size)
    print(f"  Extracted 520 embeddings in {time.time() - t0:.1f}s", flush=True)

    sim_1v = q @ c1.T
    sim_unk_1v = u @ c1.T
    ret_1v = evaluate_retrieval(sim_1v, cat_meta, f"{run_id}_1v")
    oset_1v = evaluate_open_set(sim_1v, sim_unk_1v)

    c_proto = l2_norm((c1 + c2 + c3) / 3.0)
    sim_3v = 0.55 * (q @ c_proto.T) + 0.45 * np.maximum(np.maximum(q @ c1.T, q @ c2.T), q @ c3.T)
    sim_unk_3v = 0.55 * (u @ c_proto.T) + 0.45 * np.maximum(np.maximum(u @ c1.T, u @ c2.T), u @ c3.T)
    ret_3v = evaluate_retrieval(sim_3v, cat_meta, f"{run_id}_3v")
    oset_3v = evaluate_open_set(sim_3v, sim_unk_3v)

    np.savez_compressed(EMB_DIR / f"{run_id}.npz", c1=c1, c2=c2, c3=c3, q=q, u=u)

    mcnemar_vs_base = None
    base_file = RES_DIR / "baselines_pretrained.json"
    if base_file.exists():
        base_all = json.loads(base_file.read_text())
        if args.model in base_all:
            mcnemar_vs_base = mcnemar_exact(base_all[args.model]["retrieval_1v"]["hits1"], ret_1v["hits1"])

    train_meta_path = RES_DIR / f"train_meta_{run_id}.json"
    payload = json.loads(train_meta_path.read_text()) if train_meta_path.exists() else {"run_id": run_id, "model_key": args.model, "hf_id": hf_id, "family": fam, "track": args.track}
    payload.update({
        "mcnemar_1v_vs_pretrained": mcnemar_vs_base,
        "ret_1v": ret_1v,
        "oset_1v": oset_1v,
        "ret_3v": ret_3v,
        "oset_3v": oset_3v,
    })

    out_json = RES_DIR / f"ft_{run_id}.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(
        f"\n>>> RESULT [{run_id}]\n"
        f"  1-View: Top-1={ret_1v['top1']:.1f}% Top-3={ret_1v['top3']:.1f}% Top-5={ret_1v['top5']:.1f}% MRR={ret_1v['mrr']:.4f} | "
        f"Hard={ret_1v['hard_group_top1']:.1f}% Uniq={ret_1v['unique_top1']:.1f}% SameMS_Err={ret_1v['same_ms_wrong_grade']} | "
        f"T1={ret_1v['tiers']['T1_pose']['top1']:.0f} T2={ret_1v['tiers']['T2_closeup']['top1']:.0f} "
        f"T3={ret_1v['tiers']['T3_wild_bg']['top1']:.0f} T4={ret_1v['tiers']['T4_hard_deg']['top1']:.0f} | "
        f"Unk AUC(top1/comb)={oset_1v['raw_top1']['auroc']:.3f}/{oset_1v['combined_conf']['auroc']:.3f}\n"
        f"  3-View: Top-1={ret_3v['top1']:.1f}% Top-3={ret_3v['top3']:.1f}% Top-5={ret_3v['top5']:.1f}% MRR={ret_3v['mrr']:.4f} | "
        f"T1={ret_3v['tiers']['T1_pose']['top1']:.0f} T2={ret_3v['tiers']['T2_closeup']['top1']:.0f} "
        f"T3={ret_3v['tiers']['T3_wild_bg']['top1']:.0f} T4={ret_3v['tiers']['T4_hard_deg']['top1']:.0f} | "
        f"Unk AUC(top1/comb)={oset_3v['raw_top1']['auroc']:.3f}/{oset_3v['combined_conf']['auroc']:.3f}\n"
        f"  McNemar (1v vs pretrained): {mcnemar_vs_base}",
        flush=True,
    )


if __name__ == "__main__":
    main()
