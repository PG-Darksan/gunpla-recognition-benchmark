#!/usr/bin/env python3
"""
Step 3: LoRA + Pretrained-Initialized CosFace + SupCon Metric Learning Fine-Tuning
for DINOv2 and SigLIP / SigLIP 2 on Gunpla Recognition Benchmark.

Supports two strict zero-leak training tracks:
  - disjoint:   60 unseen Gunpla kits (0 overlap with 100 catalog / 20 unknown kits)
                -> Measures pure domain-adaptation generalization to NEW unseen kits!
  - incatalog:  100 catalog kits using up to 8 non-eval Dalong views per kit
                (0 overlap with eval URL or +/-1 frames; procedural bg aug only)
                -> Measures catalog-specific adaptation on unseen eval queries (T1-T4) & unknown AUROC!
"""
import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_utils import (
    VisionEmbedder,
    CosFaceArcLoss,
    augment_gunpla_image,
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
META_DIR = EXP_DIR / "meta"
RES_DIR = EXP_DIR / "results"
CKPT_DIR = Path("/home/antigravity/ft_data/checkpoints")
EMB_DIR = Path("/home/antigravity/ft_data/ft_embs")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EMB_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REGISTRY = {
    "dinov2_base": ("facebook/dinov2-base", "dinov2"),
    "siglip2_b224": ("google/siglip2-base-patch16-224", "siglip"),
    "siglip2_b384": ("google/siglip2-base-patch16-384", "siglip"),
    "siglip1_b384": ("google/siglip-base-patch16-384", "siglip"),
}


def load_training_pool(track: str) -> list[dict]:
    """Returns list of classes: [{id, name, paths: [Path, ...]}]."""
    meta_file = META_DIR / ("disjoint_train.json" if track == "disjoint" else "in_catalog_train.json")
    raw = json.loads(meta_file.read_text())
    classes = []
    for rec in raw:
        paths = [Path(v["local_path"]) for v in rec["views"] if Path(v["local_path"]).exists()]
        if len(paths) >= 2:
            classes.append({"id": rec["id"], "name": rec["name"], "paths": paths})
    return classes


def preload_images(classes: list[dict]) -> list[list[Image.Image]]:
    """Preload training PIL images in RAM (only ~360-780 small JPEGs -> ~80MB RAM)."""
    imgs_by_cls = []
    for c in classes:
        imgs_by_cls.append([Image.open(p).convert("RGB") for p in c["paths"]])
    return imgs_by_cls


def augment_clean_anchor(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Lighter augmentation for the catalog-anchor view in each PK pair."""
    im = img.convert("RGB")
    if rng.random() < 0.25:
        im = augment_gunpla_image(im, seed=int(rng.integers(0, 1_000_000)))
        return im
    if rng.random() < 0.50:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.40:
        w, h = im.size
        sc = float(rng.uniform(0.84, 0.98))
        nw, nh = int(w * sc), int(h * sc)
        x0 = int(rng.integers(0, max(1, w - nw + 1)))
        y0 = int(rng.integers(0, max(1, h - nh + 1)))
        im = im.crop((x0, y0, x0 + nw, y0 + nh))
    return im


@torch.no_grad()
def init_cosface_prototypes(model: VisionEmbedder, proc, imgs_by_cls: list[list[Image.Image]], batch_size: int = 16) -> torch.Tensor:
    """Initialize CosFace class weights with pretrained per-class mean embeddings (up to 2 views/class for speed)."""
    model.eval()
    protos = []
    all_imgs = []
    spans = []
    for cls_imgs in imgs_by_cls:
        sub = cls_imgs[:2]
        s = len(all_imgs)
        all_imgs.extend(sub)
        spans.append((s, len(all_imgs)))
    embs = extract_embeddings(model, proc, all_imgs, batch_size=batch_size)
    for s, e in spans:
        p = embs[s:e].mean(axis=0)
        p = p / max(np.linalg.norm(p), 1e-8)
        protos.append(p)
    return torch.tensor(np.stack(protos), dtype=torch.float32)


def eval_model_all_modes(model: VisionEmbedder, proc, cat_meta, unk_meta, cat_imgs, eval_imgs, unk_imgs, v1_imgs, v2_imgs, v3_imgs, tag: str, batch_size: int = 16):
    """Evaluate 1-view catalog retrieval, 3-view catalog retrieval, and Open-Set AUROC."""
    c1 = extract_embeddings(model, proc, cat_imgs, batch_size=batch_size)
    q = extract_embeddings(model, proc, eval_imgs, batch_size=batch_size)
    u = extract_embeddings(model, proc, unk_imgs, batch_size=batch_size)

    sim_1v = q @ c1.T
    sim_unk_1v = u @ c1.T
    ret_1v = evaluate_retrieval(sim_1v, cat_meta, f"{tag}_1v")
    oset_1v = evaluate_open_set(sim_1v, sim_unk_1v)

    # 3-view prototype + max-view hybrid (matching Step 7 logic)
    c2 = extract_embeddings(model, proc, v2_imgs, batch_size=batch_size)
    c3 = extract_embeddings(model, proc, v3_imgs, batch_size=batch_size)
    c_proto = l2_norm((c1 + c2 + c3) / 3.0)
    sim_proto = q @ c_proto.T
    sim_max = np.maximum(np.maximum(q @ c1.T, q @ c2.T), q @ c3.T)
    sim_3v = 0.55 * sim_proto + 0.45 * sim_max

    sim_unk_proto = u @ c_proto.T
    sim_unk_max = np.maximum(np.maximum(u @ c1.T, u @ c2.T), u @ c3.T)
    sim_unk_3v = 0.55 * sim_unk_proto + 0.45 * sim_unk_max

    ret_3v = evaluate_retrieval(sim_3v, cat_meta, f"{tag}_3v")
    oset_3v = evaluate_open_set(sim_3v, sim_unk_3v)

    embs_pack = {"c1": c1, "c2": c2, "c3": c3, "q": q, "u": u}
    return {
        "ret_1v": ret_1v,
        "oset_1v": oset_1v,
        "ret_3v": ret_3v,
        "oset_3v": oset_3v,
    }, embs_pack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--track", required=True, choices=["disjoint", "incatalog"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--batch-p", type=int, default=8, help="Number of kits per batch (batch_size = 2 * P)")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--last-n", type=int, default=6, help="Apply LoRA to last N layers (0 = all layers)")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--scale", type=float, default=22.0)
    ap.add_argument("--supcon-w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-eval", action="store_true", help="Save adapter & metadata only; run 03b_eval_adapter.py separately")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    hf_id, fam = MODEL_REGISTRY[args.model]
    last_n = None if args.last_n <= 0 else args.last_n
    run_id = f"{args.model}__{args.track}"
    print(f"=== Starting Fine-Tuning: {run_id} ({hf_id}) ===", flush=True)
    print(f"Config: epochs={args.epochs}, steps/ep={args.steps_per_epoch}, P={args.batch_p} (B={args.batch_p*2}), lr={args.lr}, lora_r={args.lora_r}, last_n={last_n}", flush=True)

    # Load datasets
    train_classes = load_training_pool(args.track)
    imgs_by_cls = preload_images(train_classes)
    num_classes = len(train_classes)
    total_train_imgs = sum(len(x) for x in imgs_by_cls)
    print(f"Training pool [{args.track}]: {num_classes} classes, {total_train_imgs} images", flush=True)

    cat_meta, unk_meta = load_eval_metadata()
    cat_imgs, eval_imgs, unk_imgs = load_official_eval_images(cat_meta, unk_meta)
    v1_imgs, v2_imgs, v3_imgs = load_3view_catalog_images(cat_meta)

    proc = make_processor(hf_id, fam)
    model = VisionEmbedder(
        hf_id, fam,
        use_lora=True,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.1,
        target_last_n=last_n,
    )
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"Trainable backbone params: {n_train:,} / {n_tot:,} ({n_train/n_tot*100:.2f}%)", flush=True)

    # Pretrained-initialized CosFace + SupCon loss
    t_init = time.time()
    criterion = CosFaceArcLoss(
        model.embed_dim, num_classes,
        scale=args.scale, margin=args.margin, supcon_weight=args.supcon_w, supcon_temp=0.08,
    )
    init_w = init_cosface_prototypes(model, proc, imgs_by_cls, batch_size=16)
    with torch.no_grad():
        criterion.weight.copy_(init_w)
    print(f"Initialized CosFace prototypes from pretrained embeddings in {time.time()-t_init:.1f}s", flush=True)

    # Optimizer & Cosine LR scheduler with linear warmup
    total_steps = args.epochs * args.steps_per_epoch
    warmup_steps = max(5, int(total_steps * 0.12))
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.02},
        {"params": list(criterion.parameters()), "lr": args.lr * 6.0, "weight_decay": 0.01},
    ])

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop (strictly fixed schedule — never uses eval set for early stopping!)
    rng = np.random.default_rng(args.seed + 101)
    history = []
    t_train_start = time.time()
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        criterion.train()
        ep_losses = []
        t_ep = time.time()

        for _ in range(args.steps_per_epoch):
            # Sample P distinct classes x 2 distinct views (asymmetric clean anchor + wild query)
            cls_ids = rng.choice(num_classes, size=min(args.batch_p, num_classes), replace=False)
            batch_imgs = []
            batch_labels = []
            for cid in cls_ids:
                pool = imgs_by_cls[int(cid)]
                if len(pool) >= 2:
                    i1, i2 = rng.choice(len(pool), size=2, replace=False)
                else:
                    i1, i2 = 0, 0
                im_anchor = augment_clean_anchor(pool[int(i1)], rng)
                im_wild = augment_gunpla_image(pool[int(i2)], seed=int(rng.integers(0, 10_000_000)))
                batch_imgs.append(im_anchor)
                batch_imgs.append(im_wild)
                batch_labels.extend([int(cid), int(cid)])

            inputs = proc(images=batch_imgs, return_tensors="pt")
            y = torch.tensor(batch_labels, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            emb = model(inputs["pixel_values"])
            loss = criterion(emb, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ep_losses.append(float(loss.item()))

        mean_loss = float(np.mean(ep_losses))
        ep_sec = time.time() - t_ep
        cur_lr = scheduler.get_last_lr()[0]
        history.append({"epoch": ep, "loss": round(mean_loss, 4), "lr": round(cur_lr, 6), "sec": round(ep_sec, 1)})
        print(f"  [Epoch {ep:02d}/{args.epochs}] loss={mean_loss:.4f} lr={cur_lr:.2e} time={ep_sec:.1f}s", flush=True)

    train_total_sec = time.time() - t_train_start
    print(f"Training completed in {train_total_sec:.1f}s ({train_total_sec/60:.2f} min).", flush=True)

    # Save LoRA adapter weights + any extra unfrozen layernorm/head params immediately
    adapter_dir = CKPT_DIR / run_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(adapter_dir)
    extra_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" not in k and any(t in k for t in ["post_layernorm", "layernorm", "head."])}
    if extra_sd:
        torch.save(extra_sd, adapter_dir / "extra_trainable.pt")

    train_meta = {
        "run_id": run_id,
        "model_key": args.model,
        "hf_id": hf_id,
        "family": fam,
        "track": args.track,
        "config": vars(args),
        "train_classes": num_classes,
        "train_images": total_train_imgs,
        "trainable_params": n_train,
        "total_params": n_tot,
        "train_total_sec": round(train_total_sec, 1),
        "history": history,
    }
    (RES_DIR / f"train_meta_{run_id}.json").write_text(json.dumps(train_meta, ensure_ascii=False, indent=2))
    if args.skip_eval:
        print(f"Saved adapter & train_meta for {run_id}. Skipping eval (--skip-eval).", flush=True)
        return

    print("Evaluating...", flush=True)
    eval_res, embs_pack = eval_model_all_modes(
        model, proc, cat_meta, unk_meta, cat_imgs, eval_imgs, unk_imgs, v1_imgs, v2_imgs, v3_imgs,
        tag=run_id, batch_size=16,
    )

    np.savez_compressed(EMB_DIR / f"{run_id}.npz", **embs_pack)

    # Compare against pretrained baseline if available
    mcnemar_vs_base = None
    base_file = RES_DIR / "baselines_pretrained.json"
    if base_file.exists():
        base_all = json.loads(base_file.read_text())
        if args.model in base_all:
            base_hits = base_all[args.model]["retrieval_1v"]["hits1"]
            mcnemar_vs_base = mcnemar_exact(base_hits, eval_res["ret_1v"]["hits1"])

    r1 = eval_res["ret_1v"]
    r3 = eval_res["ret_3v"]
    o1 = eval_res["oset_1v"]
    o3 = eval_res["oset_3v"]
    print(
        f"\n>>> RESULT [{run_id}]\n"
        f"  1-View: Top-1={r1['top1']:.1f}% Top-3={r1['top3']:.1f}% Top-5={r1['top5']:.1f}% MRR={r1['mrr']:.4f} | "
        f"Hard={r1['hard_group_top1']:.1f}% Uniq={r1['unique_top1']:.1f}% SameMS_Err={r1['same_ms_wrong_grade']} | "
        f"T1={r1['tiers']['T1_pose']['top1']:.0f} T2={r1['tiers']['T2_closeup']['top1']:.0f} "
        f"T3={r1['tiers']['T3_wild_bg']['top1']:.0f} T4={r1['tiers']['T4_hard_deg']['top1']:.0f} | "
        f"Unk AUC(top1/comb)={o1['raw_top1']['auroc']:.3f}/{o1['combined_conf']['auroc']:.3f}\n"
        f"  3-View: Top-1={r3['top1']:.1f}% Top-3={r3['top3']:.1f}% Top-5={r3['top5']:.1f}% MRR={r3['mrr']:.4f} | "
        f"T1={r3['tiers']['T1_pose']['top1']:.0f} T2={r3['tiers']['T2_closeup']['top1']:.0f} "
        f"T3={r3['tiers']['T3_wild_bg']['top1']:.0f} T4={r3['tiers']['T4_hard_deg']['top1']:.0f} | "
        f"Unk AUC(top1/comb)={o3['raw_top1']['auroc']:.3f}/{o3['combined_conf']['auroc']:.3f}\n"
        f"  McNemar (1v vs pretrained): {mcnemar_vs_base}",
        flush=True,
    )

    out_payload = {
        "run_id": run_id,
        "model_key": args.model,
        "hf_id": hf_id,
        "family": fam,
        "track": args.track,
        "config": vars(args),
        "train_classes": num_classes,
        "train_images": total_train_imgs,
        "trainable_params": n_train,
        "total_params": n_tot,
        "train_total_sec": round(train_total_sec, 1),
        "history": history,
        "mcnemar_1v_vs_pretrained": mcnemar_vs_base,
        **eval_res,
    }
    out_json = RES_DIR / f"ft_{run_id}.json"
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2))
    print(f"Saved result JSON to {out_json}", flush=True)


if __name__ == "__main__":
    main()
