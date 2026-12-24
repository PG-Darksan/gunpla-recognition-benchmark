#!/usr/bin/env python3
"""
Shared evaluation, LoRA model builders, metric learning losses, and domain-robust
studio-to-wild data augmentations for SigLIP / DINOv2 fine-tuning benchmarks.
"""
import io
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageEnhance
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoImageProcessor, AutoModel
from peft import LoraConfig, get_peft_model

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_ASSETS = REPO_ROOT / "docs" / "assets"
BENCH_DATA_PATH = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
FT_DATA_ROOT = Path("/home/antigravity/ft_data")


def load_eval_metadata() -> tuple[list[dict], list[dict]]:
    bd = json.loads(BENCH_DATA_PATH.read_text())
    cat_meta = bd["kits"]
    unk_meta = bd["unknowns"]
    return cat_meta, unk_meta


def load_official_eval_images(cat_meta: list[dict], unk_meta: list[dict]):
    """Load the exact official benchmark images (1-view catalog, eval queries, unknowns)."""
    cat_imgs = [Image.open(DOCS_ASSETS / "catalog" / f"{m['id']}.jpg").convert("RGB") for m in cat_meta]
    eval_imgs = [Image.open(DOCS_ASSETS / "eval" / f"{m['id']}.jpg").convert("RGB") for m in cat_meta]
    unk_imgs = [Image.open(DOCS_ASSETS / "unknown" / f"{m['id']}.jpg").convert("RGB") for m in unk_meta]
    return cat_imgs, eval_imgs, unk_imgs


def load_3view_catalog_images(cat_meta: list[dict]) -> tuple[list[Image.Image], list[Image.Image], list[Image.Image]]:
    """Load v1 (official catalog) + v2 + v3 (non-eval turnaround) for 3-view prototype eval."""
    v1 = [Image.open(DOCS_ASSETS / "catalog" / f"{m['id']}.jpg").convert("RGB") for m in cat_meta]
    v2, v3 = [], []
    for i, m in enumerate(cat_meta):
        d = FT_DATA_ROOT / "in_catalog_train" / m["id"]
        p2 = d / "v2.jpg"
        p3 = d / "v3.jpg"
        v2.append(Image.open(p2).convert("RGB") if p2.exists() else v1[i])
        v3.append(Image.open(p3).convert("RGB") if p3.exists() else v2[-1])
    return v1, v2, v3


def l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def evaluate_retrieval(sim: np.ndarray, cat_meta: list[dict], name: str) -> dict:
    """Exact mirror of scripts/run_benchmarks.py evaluation metrics."""
    n = len(cat_meta)
    assert sim.shape == (n, n), f"Expected ({n},{n}), got {sim.shape}"
    ranks = []
    tier_stats = {}
    hard_hits, hard_tot = 0, 0
    uniq_hits, uniq_tot = 0, 0
    same_ms_wrong_grade = 0
    hits1_vec = []

    for qi, m in enumerate(cat_meta):
        order = np.argsort(-sim[qi])
        rank = int(np.where(order == qi)[0][0]) + 1
        ranks.append(rank)
        hit1 = rank == 1
        hit3 = rank <= 3
        hit5 = rank <= 5
        hits1_vec.append(int(hit1))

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
            if not hit1 and cat_meta[int(order[0])]["group"] == m["group"]:
                same_ms_wrong_grade += 1
        else:
            uniq_tot += 1
            uniq_hits += int(hit1)

    tiers_out = {}
    for t, ts in sorted(tier_stats.items()):
        tiers_out[t] = {
            "n": ts["n"],
            "top1": round(ts["top1"] / ts["n"] * 100, 1),
            "top3": round(ts["top3"] / ts["n"] * 100, 1),
            "top5": round(ts["top5"] / ts["n"] * 100, 1),
            "mrr": round(ts["mrr"] / ts["n"], 4),
        }

    top1_hits = sum(hits1_vec)
    top3_hits = sum(1 for r in ranks if r <= 3)
    top5_hits = sum(1 for r in ranks if r <= 5)
    return {
        "method": name,
        "top1": round(top1_hits / n * 100, 1),
        "top3": round(top3_hits / n * 100, 1),
        "top5": round(top5_hits / n * 100, 1),
        "mrr": round(float(np.mean([1.0 / r for r in ranks])), 4),
        "hard_group_top1": round(hard_hits / max(1, hard_tot) * 100, 1),
        "unique_top1": round(uniq_hits / max(1, uniq_tot) * 100, 1),
        "same_ms_wrong_grade": same_ms_wrong_grade,
        "total_errors": n - top1_hits,
        "tiers": tiers_out,
        "hits1": hits1_vec,
        "ranks": ranks,
    }


def evaluate_open_set(sim_known: np.ndarray, sim_unk: np.ndarray) -> dict:
    """Exact mirror of scripts/run_benchmarks.py::evaluate_open_set."""
    def extract_signals(S):
        s_sorted = np.sort(S, axis=1)
        top1 = s_sorted[:, -1]
        top2 = s_sorted[:, -2]
        margin = top1 - top2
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
        j = tpr - fpr
        best_i = int(np.argmax(j))
        out[label] = {
            "auroc": round(auc, 4),
            "tpr_at_best": round(float(tpr[best_i]) * 100, 1),
            "tnr_at_best": round(float(1.0 - fpr[best_i]) * 100, 1),
            "known_mean": round(float(ks.mean()), 4),
            "unk_mean": round(float(us.mean()), 4),
        }
    return out


def mcnemar_exact(hits_base: list[int], hits_new: list[int]) -> dict:
    """Exact two-sided McNemar binomial test between baseline and fine-tuned model."""
    b = sum(1 for x, y in zip(hits_base, hits_new) if x == 1 and y == 0)  # regressions
    c = sum(1 for x, y in zip(hits_base, hits_new) if x == 0 and y == 1)  # rescues
    n = b + c
    p = float(binomtest(c, n, 0.5).pvalue) if n > 0 else 1.0
    return {"rescued": c, "regressed": b, "net": c - b, "p_value": round(p, 5)}


# ---------------------------------------------------------------------------
# Procedural Studio-to-Wild Background & Smartphone Perturbation Augmentation
# (Strictly zero leakage: never touches any eval background images!)
# ---------------------------------------------------------------------------
def _make_procedural_bg(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    kind = int(rng.integers(0, 5))
    if kind == 0:
        # Green/blue hobby cutting-mat style grid + gradient wall
        hor = int(h * rng.uniform(0.25, 0.50))
        wall_col = rng.integers(140, 235, size=3)
        bg = np.full((h, w, 3), wall_col, dtype=np.float32)
        mat_col = np.array([rng.integers(20, 55), rng.integers(75, 130), rng.integers(55, 105)], dtype=np.float32)
        bg[hor:, :] = mat_col
        step = int(rng.integers(16, 36))
        line_c = np.clip(mat_col + 95, 0, 255)
        for x in range(0, w, step):
            bg[hor:, x:x+1] = line_c
        for y in range(hor, h, step):
            bg[y:y+1, :] = line_c
        bg += rng.normal(0, 8, bg.shape)
        bg = cv2.GaussianBlur(np.clip(bg, 0, 255).astype(np.uint8), (5, 5), 0)
        return bg
    elif kind == 1:
        # Warm wooden desk / shelf horizontal woodgrain
        base = np.array([rng.integers(95, 175), rng.integers(65, 125), rng.integers(38, 85)], dtype=np.float32)
        ys = np.linspace(0, rng.uniform(6, 18), h)[:, None]
        xs = np.linspace(0, rng.uniform(2, 6), w)[None, :]
        wave = np.sin(ys * 3.1 + np.sin(xs * 2.0)) * rng.uniform(8, 22)
        bg = np.clip(base[None, None, :] + wave[:, :, None] + rng.normal(0, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(bg, (7, 7), 0)
    elif kind == 2:
        # Cluttered room bokeh (random colored rectangles/circles blurred)
        bg = np.full((h, w, 3), rng.integers(40, 210, size=3), dtype=np.uint8)
        for _ in range(int(rng.integers(12, 30))):
            col = tuple(int(c) for c in rng.integers(15, 245, size=3))
            if rng.random() < 0.6:
                x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
                x2 = min(w, x1 + int(rng.integers(w // 8, w // 2)))
                y2 = min(h, y1 + int(rng.integers(h // 8, h // 2)))
                cv2.rectangle(bg, (x1, y1), (x2, y2), col, -1)
            else:
                cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
                rad = int(rng.integers(10, max(12, min(w, h) // 4)))
                cv2.circle(bg, (cx, cy), rad, col, -1)
        k = int(rng.choice([9, 15, 21]))
        return cv2.GaussianBlur(bg, (k, k), 0)
    elif kind == 3:
        # Dark display case / dim indoor gradient
        c1 = rng.integers(18, 70, size=3).astype(np.float32)
        c2 = rng.integers(50, 140, size=3).astype(np.float32)
        t = np.linspace(0, 1, h)[:, None, None]
        bg = c1 * (1 - t) + c2 * t + rng.normal(0, 7, (h, w, 3))
        return np.clip(bg, 0, 255).astype(np.uint8)
    else:
        # Bright textured wall / fabric noise
        base = rng.integers(160, 245, size=3).astype(np.float32)
        low = rng.normal(0, 25, (max(8, h // 16), max(8, w // 16), 3)).astype(np.float32)
        low = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = np.clip(base + low, 0, 255).astype(np.uint8)
        return bg


def _replace_studio_bg(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Fast border-floodfill studio background replacement with procedural real-world bg."""
    arr = np.array(img)
    h, w = arr.shape[:2]
    # Sample border pixels to estimate uniform studio background color
    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    bg_med = np.median(border, axis=0)
    # Check if borders are relatively uniform studio bg
    diff_border = np.abs(border.astype(np.float32) - bg_med[None, :]).max(axis=1)
    if float(np.percentile(diff_border, 70)) > 45.0:
        return img

    # Flood-fill from 4 corners to get connected background mask (avoids eating white inner armor!)
    tol = int(rng.integers(14, 28))
    mask = np.zeros((h + 2, w + 2), np.uint8)
    work = arr.copy()
    flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0)]:
        if mask[sy + 1, sx + 1] == 0:
            if np.abs(arr[sy, sx].astype(np.float32) - bg_med).max() < 40:
                cv2.floodFill(work, mask, (sx, sy), 0, (tol, tol, tol), (tol, tol, tol), flags)

    bg_mask = (mask[1:-1, 1:-1] > 0).astype(np.float32)
    fg_ratio = 1.0 - float(bg_mask.mean())
    if fg_ratio < 0.12 or fg_ratio > 0.92:
        return img

    # Soften mask edge slightly
    bg_alpha = cv2.GaussianBlur(bg_mask, (5, 5), 0)[:, :, None]
    proc_bg = _make_procedural_bg(w, h, rng).astype(np.float32)
    comp = arr.astype(np.float32) * (1.0 - bg_alpha) + proc_bg * bg_alpha
    return Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))


def augment_gunpla_image(img: Image.Image, seed: int | None = None) -> Image.Image:
    """Domain-robust augmentation simulating T1 (pose/flip), T2 (closeup), T3 (wild bg), T4 (tilt/blur/lighting)."""
    rng = np.random.default_rng(seed)
    im = img.convert("RGB")

    # 1. Procedural studio-background replacement (55% probability)
    if rng.random() < 0.55:
        im = _replace_studio_bg(im, rng)

    # 2. Horizontal flip (50%)
    if rng.random() < 0.50:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # 3. Handheld tilt / slight rotation (45%)
    if rng.random() < 0.45:
        angle = float(rng.uniform(-14.0, 14.0))
        border_c = tuple(int(c) for c in np.median(np.array(im)[0, :, :], axis=0))
        im = im.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=border_c)

    # 4. Random resized crop / closeup simulation (65%)
    if rng.random() < 0.65:
        w, h = im.size
        scale = float(rng.uniform(0.55, 0.96))
        # Slight bias toward upper-body closeups (T2_closeup)
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        x0 = int(rng.integers(0, max(1, w - nw + 1)))
        max_y = max(1, h - nh + 1)
        y0 = int(rng.integers(0, max(1, int(max_y * 0.65) + 1))) if rng.random() < 0.5 else int(rng.integers(0, max_y))
        im = im.crop((x0, y0, x0 + nw, y0 + nh))

    # 5. Color/lighting/exposure jitter (60%)
    if rng.random() < 0.60:
        im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.75, 1.25)))
        im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.78, 1.25)))
        im = ImageEnhance.Color(im).enhance(float(rng.uniform(0.80, 1.22)))

    # 6. Mild blur or JPEG compression artifact (30%)
    if rng.random() < 0.25:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.3))))
    if rng.random() < 0.25:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=int(rng.integers(45, 82)))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    return im


# ---------------------------------------------------------------------------
# Unified Vision Encoder Wrapper + LoRA Builder
# ---------------------------------------------------------------------------
class VisionEmbedder(nn.Module):
    """Wraps HuggingFace SigLIP/SigLIP2/DINOv2 vision encoders with L2-normalized embedding output."""
    def __init__(self, hf_id: str, family: str, use_lora: bool = False, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.1, target_last_n: int | None = None):
        super().__init__()
        self.hf_id = hf_id
        self.family = family  # "siglip" or "dinov2"
        base = AutoModel.from_pretrained(hf_id)
        if family == "siglip":
            self.backbone = base.vision_model if hasattr(base, "vision_model") else base
            self.embed_dim = self.backbone.config.hidden_size
        elif family == "dinov2":
            self.backbone = base
            self.embed_dim = self.backbone.config.hidden_size
        else:
            raise ValueError(f"Unknown family: {family}")

        if use_lora:
            if family == "siglip":
                target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
            else:
                target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

            # Optionally restrict LoRA to the last N transformer layers for speed & stability
            layers_to_transform = None
            if target_last_n is not None:
                n_layers = self.backbone.config.num_hidden_layers
                layers_to_transform = list(range(max(0, n_layers - target_last_n), n_layers))

            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                layers_to_transform=layers_to_transform,
                layers_pattern=("layers" if family == "siglip" else "layer") if layers_to_transform is not None else None,
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, cfg)
            # Also allow final LayerNorm / head probe to adapt slightly
            for name, p in self.backbone.named_parameters():
                if any(k in name for k in ["post_layernorm", "layernorm", "head.attention", "head.layernorm"]):
                    if "encoder" not in name and "embeddings" not in name:
                        p.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.backbone(pixel_values=pixel_values)
        if self.family == "siglip":
            if hasattr(out, "pooler_output") and out.pooler_output is not None:
                feat = out.pooler_output
            else:
                feat = out.last_hidden_state.mean(dim=1)
        else:
            # DINOv2: exact same pooling as run_benchmarks.py (0.5 * CLS + 0.5 * patch_mean)
            hs = out.last_hidden_state
            cls_tok = hs[:, 0]
            patch_mean = hs[:, 1:].mean(dim=1)
            feat = 0.5 * F.normalize(cls_tok, dim=-1) + 0.5 * F.normalize(patch_mean, dim=-1)
        return F.normalize(feat.float(), dim=-1)


class CosFaceArcLoss(nn.Module):
    """Additive Angular/Cosine Margin (CosFace / ArcFace) + Multi-Positive SupCon hybrid loss."""
    def __init__(self, embed_dim: int, num_classes: int, scale: float = 22.0, margin: float = 0.25, supcon_weight: float = 0.5, supcon_temp: float = 0.08):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.supcon_weight = supcon_weight
        self.supcon_temp = supcon_temp

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # emb is already L2-normalized [B, D]
        w = F.normalize(self.weight, dim=-1)
        cos = F.linear(emb, w)
        one_hot = F.one_hot(labels, num_classes=w.size(0)).float()
        logits = self.scale * (cos - one_hot * self.margin)
        loss_cosface = F.cross_entropy(logits, labels, label_smoothing=0.05)

        # Multi-positive Supervised Contrastive Loss within batch
        sim = (emb @ emb.t()) / self.supcon_temp
        B = emb.size(0)
        eye = torch.eye(B, device=emb.device, dtype=torch.bool)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        sim_masked = sim.masked_fill(eye, -1e9)
        log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
        pos_cnt = pos_mask.sum(dim=1)
        valid = pos_cnt > 0
        if valid.any():
            loss_supcon = -(log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_cnt[valid].float()
            loss_supcon = loss_supcon.mean()
        else:
            loss_supcon = emb.new_tensor(0.0)

        return loss_cosface + self.supcon_weight * loss_supcon


@torch.no_grad()
def extract_embeddings(model: VisionEmbedder, processor, imgs: list[Image.Image], batch_size: int = 16) -> np.ndarray:
    model.eval()
    embs = []
    for i in range(0, len(imgs), batch_size):
        inputs = processor(images=imgs[i:i + batch_size], return_tensors="pt")
        feat = model(inputs["pixel_values"])
        embs.append(feat.cpu().numpy())
    return np.concatenate(embs, axis=0)


def make_processor(hf_id: str, family: str):
    if family == "dinov2":
        # Match run_benchmarks.py: standard processor for raw images
        return AutoImageProcessor.from_pretrained(hf_id)
    return AutoImageProcessor.from_pretrained(hf_id)
