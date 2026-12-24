#!/usr/bin/env python3
"""
Step 2: Measure Pretrained (Zero-shot, no fine-tuning) baselines on the exact
official benchmark (100 catalog x 100 eval + 20 unknowns) and profile CPU
LoRA forward+backward step latency so training schedules are accurately budgeted.
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_utils import (
    VisionEmbedder,
    CosFaceArcLoss,
    extract_embeddings,
    evaluate_retrieval,
    evaluate_open_set,
    load_eval_metadata,
    load_official_eval_images,
    make_processor,
)

torch.set_num_threads(4)

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("dinov2_base", "facebook/dinov2-base", "dinov2"),
    ("siglip2_b224", "google/siglip2-base-patch16-224", "siglip"),
    ("siglip2_b384", "google/siglip2-base-patch16-384", "siglip"),
    ("siglip1_b384", "google/siglip-base-patch16-384", "siglip"),
]


def main():
    cat_meta, unk_meta = load_eval_metadata()
    cat_imgs, eval_imgs, unk_imgs = load_official_eval_images(cat_meta, unk_meta)
    print(f"Loaded official eval set: cat={len(cat_imgs)}, eval={len(eval_imgs)}, unk={len(unk_imgs)}", flush=True)

    results = {}
    emb_dir = Path("/home/antigravity/ft_data/baseline_embs")
    emb_dir.mkdir(parents=True, exist_ok=True)

    for key, hf_id, fam in MODELS:
        print(f"\n=== [{key}] {hf_id} ===", flush=True)
        proc = make_processor(hf_id, fam)
        model = VisionEmbedder(hf_id, fam, use_lora=False)

        t0 = time.time()
        c_emb = extract_embeddings(model, proc, cat_imgs, batch_size=16)
        q_emb = extract_embeddings(model, proc, eval_imgs, batch_size=16)
        u_emb = extract_embeddings(model, proc, unk_imgs, batch_size=16)
        dt = time.time() - t0
        ms_per_img = dt / (len(cat_imgs) + len(eval_imgs) + len(unk_imgs)) * 1000.0

        sim_known = q_emb @ c_emb.T
        sim_unk = u_emb @ c_emb.T
        ret = evaluate_retrieval(sim_known, cat_meta, f"{key}_pretrained_1v")
        oset = evaluate_open_set(sim_known, sim_unk)

        np.savez_compressed(emb_dir / f"{key}_1v.npz", c=c_emb, q=q_emb, u=u_emb)

        # Profile 1 training step with LoRA (last 6 layers vs all 12 layers, batch=16)
        del model
        gc.collect()
        step_times = {}
        sample_px = proc(images=cat_imgs[:16], return_tensors="pt")["pixel_values"]
        sample_y = torch.arange(16) % 8
        for tag, last_n in [("lora_last6", 6), ("lora_all12", None)]:
            m_ft = VisionEmbedder(hf_id, fam, use_lora=True, lora_r=16, lora_alpha=32, target_last_n=last_n)
            crit = CosFaceArcLoss(m_ft.embed_dim, 100)
            m_ft.train()
            t1 = time.time()
            emb = m_ft(sample_px)
            loss = crit(emb, sample_y)
            loss.backward()
            step_times[tag] = round(time.time() - t1, 2)
            n_train = sum(p.numel() for p in m_ft.parameters() if p.requires_grad)
            n_tot = sum(p.numel() for p in m_ft.parameters())
            if tag == "lora_last6":
                trainable_info = {"last6_params": n_train, "total_params": n_tot}
            else:
                trainable_info["all12_params"] = n_train
            del m_ft, crit
            gc.collect()

        results[key] = {
            "hf_id": hf_id,
            "family": fam,
            "ms_per_img_infer": round(ms_per_img, 1),
            "step_sec_b16": step_times,
            "trainable_info": trainable_info,
            "retrieval_1v": ret,
            "open_set_1v": oset,
        }
        print(
            f"  Top-1={ret['top1']:.1f}% Top-3={ret['top3']:.1f}% Top-5={ret['top5']:.1f}% MRR={ret['mrr']:.4f} | "
            f"T1={ret['tiers']['T1_pose']['top1']:.0f} T2={ret['tiers']['T2_closeup']['top1']:.0f} "
            f"T3={ret['tiers']['T3_wild_bg']['top1']:.0f} T4={ret['tiers']['T4_hard_deg']['top1']:.0f} | "
            f"Unk AUC(top1/comb)={oset['raw_top1']['auroc']:.3f}/{oset['combined_conf']['auroc']:.3f} | "
            f"infer={ms_per_img:.0f}ms/img, train_b16={step_times}",
            flush=True,
        )

    out_path = OUT_DIR / "baselines_pretrained.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved pretrained baselines to {out_path}", flush=True)


if __name__ == "__main__":
    main()
