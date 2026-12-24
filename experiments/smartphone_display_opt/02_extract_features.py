#!/usr/bin/env python3
"""Phase 2A (Ultra-Fast Single-Pass CPU Edition):
- Single-pass DINOv2 extraction (outputs BOTH global CLS+Mean embedding AND dense foreground patches in 1 forward pass!)
- Mathematically exact D4 factorization (Catalog {I, Flip} x Query {R0, R90, R180, R270})
- Full 10-variant preprocessing ablation on fast SigLIP2-Base-224
- Diverse 6-backbone scaling & heterogeneity study (SigLIP2-224, SigLIP2-384, SigLIP1-224, DINOv2-Base, DINOv2-reg4-Large, OpenCLIP ConvNeXt-Base CNN)
"""
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(4)

UNPACKED_ASSETS = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked/blobs/assets/cd"
)
PREPROC_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/preproc"
)
FEAT_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/features"
)


def pad_square(pil_img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    out = Image.new("RGB", (side, side), fill)
    out.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return out


def load_split_images(variant: str, dom: str, split: str) -> Tuple[List[str], List[Image.Image]]:
    d = (UNPACKED_ASSETS / dom / split) if variant == "raw" else (PREPROC_ROOT / variant / dom / split)
    files = sorted(d.glob("*.jpg"))
    ids = [f.stem for f in files]
    imgs = [pad_square(Image.open(f).convert("RGB")) for f in files]
    return ids, imgs


def load_masks_for_variant(variant: str, dom: str, split: str, ids: List[str]) -> List[np.ndarray]:
    if variant == "raw":
        d = PREPROC_ROOT / "masks" / dom / split
        return [
            np.array(Image.open(d / f"{xid}.png").convert("L")) if (d / f"{xid}.png").exists() else np.full((64, 64), 255, dtype=np.uint8)
            for xid in ids
        ]
    d = PREPROC_ROOT / variant / dom / split
    masks = []
    for xid in ids:
        arr = np.array(Image.open(d / f"{xid}.jpg").convert("RGB"))
        m = ((arr < 246).any(axis=-1)).astype(np.uint8) * 255
        if m.mean() < 5:
            m = np.full(arr.shape[:2], 255, dtype=np.uint8)
        masks.append(m)
    return masks


@torch.inference_mode()
def encode_hf_vision(
    imgs: List[Image.Image],
    batch_size: int,
    mode: str,
    processor,
    model,
    masks: List[np.ndarray] = None,
):
    """Single-pass encoder. If mode=='dinov2' and masks is given, returns (embs, patch_grids, fg_grids)."""
    embs, patch_grids, fg_grids = [], [], []
    n_reg = getattr(model.config, "num_register_tokens", 0)
    for i in range(0, len(imgs), batch_size):
        batch = imgs[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        if mode == "siglip":
            out = model.get_image_features(**inputs)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            out = F.normalize(out.float(), dim=-1)
            embs.append(out.cpu().numpy().astype(np.float32))
        elif mode == "dinov2":
            h = model(**inputs).last_hidden_state
            cls = h[:, 0, :]
            patches = h[:, 1 + n_reg :, :]
            g_emb = torch.cat([F.normalize(cls.float(), dim=-1), F.normalize(patches.float().mean(dim=1), dim=-1)], dim=-1)
            g_emb = F.normalize(g_emb, dim=-1)
            embs.append(g_emb.cpu().numpy().astype(np.float32))
            if masks is not None:
                pn = F.normalize(patches.float(), dim=-1)
                B, L, D = pn.shape
                G = int(round(L ** 0.5))
                patch_grids.append(pn.reshape(B, G, G, D).cpu().numpy().astype(np.float16))
                for m in masks[i : i + batch_size]:
                    mh, mw = m.shape[:2]
                    side = max(mh, mw)
                    sq = np.zeros((side, side), dtype=np.uint8)
                    sq[(side - mh) // 2 : (side - mh) // 2 + mh, (side - mw) // 2 : (side - mw) // 2 + mw] = m
                    gm = cv2.resize(sq, (G, G), interpolation=cv2.INTER_AREA) > 40
                    if gm.sum() < 4:
                        gm = np.ones((G, G), dtype=bool)
                    fg_grids.append(gm)
    E = np.concatenate(embs, axis=0)
    if masks is not None and mode == "dinov2":
        return E, np.concatenate(patch_grids, axis=0), np.stack(fg_grids, axis=0)
    return E


def run_backbone_suite(
    backbone_key: str,
    model_id: str,
    mode: str,
    variant_plan: Dict[str, List[str]],
    d4_variants: List[str],
    tilt_variants: List[str],
    patch_variants: List[str] = (),
    batch_size: int = 24,
):
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor

    out_dir = FEAT_ROOT / backbone_key
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"\n=== Loading backbone: {backbone_key} ({model_id}) ===", flush=True)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()
    print(f"Loaded {backbone_key} in {time.time() - t0:.1f}s", flush=True)

    for task_key, variants in variant_plan.items():
        dom, split = task_key.split("/")
        for var in variants:
            npy_path = out_dir / f"{dom}_{split}_{var}.npy"
            p_path = out_dir / f"{dom}_{split}_{var}_patches.npz"
            need_patches = (mode == "dinov2") and (var in patch_variants) and (not p_path.exists())
            ids, imgs = load_split_images(var, dom, split)

            if (not npy_path.exists()) or need_patches:
                ts = time.time()
                if need_patches:
                    masks = load_masks_for_variant(var, dom, split, ids)
                    emb, pg, fg = encode_hf_vision(imgs, batch_size, mode, processor, model, masks=masks)
                    np.save(npy_path, emb)
                    np.savez_compressed(p_path, patches=pg, fg=fg)
                    print(f"  [{backbone_key}] {dom}/{split} {var}: emb={emb.shape} + patches={pg.shape} ({time.time()-ts:.1f}s)", flush=True)
                else:
                    emb = encode_hf_vision(imgs, batch_size, mode, processor, model)
                    np.save(npy_path, emb)
                    print(f"  [{backbone_key}] {dom}/{split} {var}: emb={emb.shape} ({time.time()-ts:.1f}s)", flush=True)

            if split == "p_cat" and var in d4_variants:
                f2_path = out_dir / f"{dom}_{split}_{var}_flip2.npy"
                if not f2_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    fl_emb = encode_hf_vision([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs], batch_size, mode, processor, model)
                    np.save(f2_path, np.stack([base_emb, fl_emb], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} flip2 ({time.time()-ts:.1f}s)", flush=True)

            if split == "p_query" and var in d4_variants:
                r4_path = out_dir / f"{dom}_{split}_{var}_rot4.npy"
                if not r4_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    r90 = encode_hf_vision([im.rotate(90, expand=True) for im in imgs], batch_size, mode, processor, model)
                    r180 = encode_hf_vision([im.rotate(180, expand=True) for im in imgs], batch_size, mode, processor, model)
                    r270 = encode_hf_vision([im.rotate(270, expand=True) for im in imgs], batch_size, mode, processor, model)
                    np.save(r4_path, np.stack([base_emb, r90, r180, r270], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} rot4 ({time.time()-ts:.1f}s)", flush=True)

            if split == "m_eval" and var in tilt_variants:
                tl_path = out_dir / f"{dom}_{split}_{var}_tilt4.npy"
                if not tl_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    fl = encode_hf_vision([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs], batch_size, mode, processor, model)
                    tm = encode_hf_vision([im.rotate(-18, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) for im in imgs], batch_size, mode, processor, model)
                    tp = encode_hf_vision([im.rotate(18, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) for im in imgs], batch_size, mode, processor, model)
                    np.save(tl_path, np.stack([base_emb, fl, tm, tp], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} tilt4 ({time.time()-ts:.1f}s)", flush=True)

            if split == "m_cat" and var in tilt_variants:
                fl_path = out_dir / f"{dom}_{split}_{var}_flip.npy"
                if not fl_path.exists():
                    ts = time.time()
                    fl = encode_hf_vision([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs], batch_size, mode, processor, model)
                    np.save(fl_path, fl)
                    print(f"  [{backbone_key}] {dom}/{split} {var} flip ({time.time()-ts:.1f}s)", flush=True)


@torch.inference_mode()
def run_openclip_convnext(variant_plan: Dict[str, List[str]], d4_variants: List[str], tilt_variants: List[str]):
    import open_clip

    backbone_key = "convnext_base"
    out_dir = FEAT_ROOT / backbone_key
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("\n=== Loading OpenCLIP ConvNeXt-Base-W (CNN inductive bias) ===", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "convnext_base_w", pretrained="laion2b_s13b_b82k_augreg"
    )
    model.eval()
    print(f"Loaded ConvNeXt-Base in {time.time()-t0:.1f}s", flush=True)

    def encode_imgs(imgs: List[Image.Image], bs: int = 24) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), bs):
            x = torch.stack([preprocess(im) for im in imgs[i : i + bs]])
            f = F.normalize(model.encode_image(x).float(), dim=-1)
            out.append(f.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    for task_key, variants in variant_plan.items():
        dom, split = task_key.split("/")
        for var in variants:
            npy_path = out_dir / f"{dom}_{split}_{var}.npy"
            _, imgs = load_split_images(var, dom, split)
            if not npy_path.exists():
                ts = time.time()
                emb = encode_imgs(imgs)
                np.save(npy_path, emb)
                print(f"  [{backbone_key}] {dom}/{split} {var}: {emb.shape} ({time.time()-ts:.1f}s)", flush=True)
            if split == "p_cat" and var in d4_variants:
                f2_path = out_dir / f"{dom}_{split}_{var}_flip2.npy"
                if not f2_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    fl = encode_imgs([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs])
                    np.save(f2_path, np.stack([base_emb, fl], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} flip2 ({time.time()-ts:.1f}s)", flush=True)
            if split == "p_query" and var in d4_variants:
                r4_path = out_dir / f"{dom}_{split}_{var}_rot4.npy"
                if not r4_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    r90 = encode_imgs([im.rotate(90, expand=True) for im in imgs])
                    r180 = encode_imgs([im.rotate(180, expand=True) for im in imgs])
                    r270 = encode_imgs([im.rotate(270, expand=True) for im in imgs])
                    np.save(r4_path, np.stack([base_emb, r90, r180, r270], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} rot4 ({time.time()-ts:.1f}s)", flush=True)
            if split == "m_eval" and var in tilt_variants:
                tl_path = out_dir / f"{dom}_{split}_{var}_tilt4.npy"
                if not tl_path.exists():
                    ts = time.time()
                    base_emb = np.load(npy_path)
                    fl = encode_imgs([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs])
                    tm = encode_imgs([im.rotate(-18, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) for im in imgs])
                    tp = encode_imgs([im.rotate(18, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) for im in imgs])
                    np.save(tl_path, np.stack([base_emb, fl, tm, tp], axis=1))
                    print(f"  [{backbone_key}] {dom}/{split} {var} tilt4 ({time.time()-ts:.1f}s)", flush=True)
            if split == "m_cat" and var in tilt_variants:
                fl_path = out_dir / f"{dom}_{split}_{var}_flip.npy"
                if not fl_path.exists():
                    np.save(fl_path, encode_imgs([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs]))


def extract_multicrop_views(backbone_key: str, model_id: str, mode: str, batch_size: int = 24):
    """Hypothesis H13: 3-position horizontal sliding crops (left 55%, center 55%, right 55%) + full
    to automatically lock onto the actual smartphone/monitor inside wide review photos containing boxes/desks."""
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor

    out_dir = FEAT_ROOT / backbone_key
    out_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(model_id) if mode == "siglip" else AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).eval()

    def make_3crops(im: Image.Image) -> List[Image.Image]:
        w, h = im.size
        cw = max(32, int(round(w * 0.56)))
        ch = max(32, int(round(h * 0.85)))
        if w >= h * 1.15:
            # Wide photo (e.g., Notebookcheck desk+box+phone): Left / Center / Right crops
            xs = [0, max(0, (w - cw) // 2), max(0, w - cw)]
            return [pad_square(im.crop((x, 0, x + cw, h))) for x in xs]
        else:
            # Tall or square photo: Top / Center / Bottom crops
            ys = [0, max(0, (h - ch) // 2), max(0, h - ch)]
            return [pad_square(im.crop((0, y, w, y + ch))) for y in ys]

    for dom in ["smartphone", "display"]:
        for split in ["m_cat", "m_eval"]:
            p = out_dir / f"{dom}_{split}_mcrop3.npy"
            if p.exists():
                continue
            ts = time.time()
            files = sorted((UNPACKED_ASSETS / dom / split).glob("*.jpg"))
            all_crops = []
            for f in files:
                im = Image.open(f).convert("RGB")
                all_crops.extend(make_3crops(im))
            emb = encode_hf_vision(all_crops, batch_size, mode, processor, model).reshape(len(files), 3, -1)
            np.save(p, emb)
            print(f"  [H13 mcrop3/{backbone_key}] {dom}/{split}: {emb.shape} ({time.time()-ts:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=[
            "ablation_parts",
            "ablation_dp_model",
            "bbox_d4_s2",
            "dinov2_base",
            "dinov2_base_model",
            "dinov2_base_parts",
            "dinov2_large",
            "dinov2_large_model",
            "dinov2_large_sp_model",
            "dinov2_large_dp_model",
            "dinov2_large_parts",
            "siglip2_384",
            "siglip2_384_model",
            "siglip2_384_parts",
            "siglip2_384_sp_parts",
            "siglip2_384_dp_parts",
            "siglip1_224",
            "convnext_base",
            "convnext_model",
            "convnext_parts",
            "multicrop",
        ],
        required=True,
    )
    args = ap.parse_args()
    FEAT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    if args.stage == "ablation_parts":
        plan = {
            "smartphone/p_cat": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "silhouette", "gray_edge"],
            "smartphone/p_query": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "silhouette", "gray_edge"],
            "display/p_cat": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "silhouette", "gray_edge"],
            "display/p_query": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "silhouette", "gray_edge"],
        }
        run_backbone_suite(
            "siglip2_base_224",
            "google/siglip2-base-patch16-224",
            "siglip",
            plan,
            d4_variants=["deskew", "silhouette"],
            tilt_variants=[],
            batch_size=32,
        )

    elif args.stage == "ablation_dp_model":
        plan = {
            "display/m_cat": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "soft_bg", "dp_stand", "dp_stand_raw", "dp_frame", "gray_edge"],
            "display/m_eval": ["raw", "bbox_lum", "rembg_white", "rembg_main", "deskew", "soft_bg", "dp_stand", "dp_stand_raw", "dp_frame", "gray_edge"],
        }
        run_backbone_suite(
            "siglip2_base_224",
            "google/siglip2-base-patch16-224",
            "siglip",
            plan,
            d4_variants=[],
            tilt_variants=["raw"],
            batch_size=32,
        )

    elif args.stage == "bbox_d4_s2":
        plan = {
            "smartphone/p_cat": ["bbox_lum"],
            "smartphone/p_query": ["bbox_lum"],
            "display/p_cat": ["bbox_lum"],
            "display/p_query": ["bbox_lum"],
        }
        run_backbone_suite(
            "siglip2_base_224",
            "google/siglip2-base-patch16-224",
            "siglip",
            plan,
            d4_variants=["bbox_lum"],
            tilt_variants=[],
            batch_size=32,
        )

    elif args.stage in ("dinov2_base", "dinov2_base_model", "dinov2_base_parts"):
        plan_m = {
            "smartphone/m_cat": ["raw", "rembg_main"],
            "smartphone/m_eval": ["raw", "rembg_main"],
            "display/m_cat": ["raw", "dp_stand_raw", "dp_frame"],
            "display/m_eval": ["raw", "dp_stand_raw", "dp_frame"],
        }
        plan_p = {
            "smartphone/p_cat": ["bbox_lum", "silhouette"],
            "smartphone/p_query": ["bbox_lum", "silhouette"],
            "display/p_cat": ["bbox_lum", "silhouette"],
            "display/p_query": ["bbox_lum", "silhouette"],
        }
        plan = plan_m if args.stage == "dinov2_base_model" else (plan_p if args.stage == "dinov2_base_parts" else {**plan_m, **plan_p})
        run_backbone_suite(
            "dinov2_base",
            "facebook/dinov2-base",
            "dinov2",
            plan,
            d4_variants=["bbox_lum", "silhouette"],
            tilt_variants=["raw"],
            patch_variants=["raw", "bbox_lum"],
            batch_size=32,
        )

    elif args.stage in ("dinov2_large", "dinov2_large_model", "dinov2_large_sp_model", "dinov2_large_dp_model", "dinov2_large_parts"):
        plan_sp_m = {
            "smartphone/m_cat": ["raw"],
            "smartphone/m_eval": ["raw"],
        }
        plan_dp_m = {
            "display/m_cat": ["raw", "dp_stand_raw"],
            "display/m_eval": ["raw", "dp_stand_raw"],
        }
        plan_p = {
            "smartphone/p_cat": ["bbox_lum"],
            "smartphone/p_query": ["bbox_lum"],
            "display/p_cat": ["bbox_lum"],
            "display/p_query": ["bbox_lum"],
        }
        if args.stage == "dinov2_large_sp_model":
            plan = plan_sp_m
        elif args.stage == "dinov2_large_dp_model":
            plan = plan_dp_m
        elif args.stage == "dinov2_large_model":
            plan = {**plan_sp_m, **plan_dp_m}
        elif args.stage == "dinov2_large_parts":
            plan = plan_p
        else:
            plan = {**plan_sp_m, **plan_dp_m, **plan_p}
        run_backbone_suite(
            "dinov2_reg_large",
            "facebook/dinov2-with-registers-large",
            "dinov2",
            plan,
            d4_variants=[],
            tilt_variants=[],
            patch_variants=["raw", "bbox_lum"],
            batch_size=16,
        )

    elif args.stage in ("siglip2_384", "siglip2_384_model", "siglip2_384_parts", "siglip2_384_sp_parts", "siglip2_384_dp_parts"):
        plan_m = {
            "smartphone/m_cat": ["raw"],
            "smartphone/m_eval": ["raw"],
            "display/m_cat": ["raw", "dp_stand_raw"],
            "display/m_eval": ["raw", "dp_stand_raw"],
        }
        plan_sp_p = {
            "smartphone/p_cat": ["bbox_lum", "silhouette"],
            "smartphone/p_query": ["bbox_lum", "silhouette"],
        }
        plan_dp_p = {
            "display/p_cat": ["bbox_lum", "silhouette"],
            "display/p_query": ["bbox_lum", "silhouette"],
        }
        if args.stage == "siglip2_384_model":
            plan = plan_m
        elif args.stage == "siglip2_384_sp_parts":
            plan = plan_sp_p
        elif args.stage == "siglip2_384_dp_parts":
            plan = plan_dp_p
        elif args.stage == "siglip2_384_parts":
            plan = {**plan_sp_p, **plan_dp_p}
        else:
            plan = {**plan_m, **plan_sp_p, **plan_dp_p}
        run_backbone_suite(
            "siglip2_base_384",
            "google/siglip2-base-patch16-384",
            "siglip",
            plan,
            d4_variants=["bbox_lum"],
            tilt_variants=[],
            batch_size=16,
        )

    elif args.stage == "siglip1_224":
        plan = {
            "smartphone/m_cat": ["raw"],
            "smartphone/m_eval": ["raw"],
            "smartphone/p_cat": ["bbox_lum", "silhouette"],
            "smartphone/p_query": ["bbox_lum", "silhouette"],
            "display/m_cat": ["raw", "dp_stand_raw"],
            "display/m_eval": ["raw", "dp_stand_raw"],
            "display/p_cat": ["bbox_lum", "silhouette"],
            "display/p_query": ["bbox_lum", "silhouette"],
        }
        run_backbone_suite(
            "siglip1_base_224",
            "google/siglip-base-patch16-224",
            "siglip",
            plan,
            d4_variants=["bbox_lum"],
            tilt_variants=["raw"],
            batch_size=32,
        )

    elif args.stage in ("convnext_base", "convnext_model", "convnext_parts"):
        plan_m = {
            "smartphone/m_cat": ["raw"],
            "smartphone/m_eval": ["raw"],
            "display/m_cat": ["raw", "dp_stand_raw"],
            "display/m_eval": ["raw", "dp_stand_raw"],
        }
        plan_p = {
            "smartphone/p_cat": ["bbox_lum", "silhouette"],
            "smartphone/p_query": ["bbox_lum", "silhouette"],
            "display/p_cat": ["bbox_lum", "silhouette"],
            "display/p_query": ["bbox_lum", "silhouette"],
        }
        plan = plan_m if args.stage == "convnext_model" else (plan_p if args.stage == "convnext_parts" else {**plan_m, **plan_p})
        run_openclip_convnext(plan, d4_variants=["bbox_lum", "silhouette"], tilt_variants=["raw"])

    elif args.stage == "multicrop":
        extract_multicrop_views("siglip2_base_224", "google/siglip2-base-patch16-224", "siglip", batch_size=32)
        extract_multicrop_views("dinov2_base", "facebook/dinov2-base", "dinov2", batch_size=32)

    print(f"\nStage '{args.stage}' COMPLETE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
