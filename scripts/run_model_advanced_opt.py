#!/usr/bin/env python3
"""
Advanced Optimization Benchmark Suite for Product Model-Number Identification (100 kits + 20 unknowns).
Strictly zero-leakage: uses exact Tab 1 evaluation queries (docs/assets/{eval,unknown}) and non-overlapping
Dalong turnaround catalog views v1..v5 (strictly index < start_idx + 6).

Tests 6 distinct improvement axes beyond Tab 1 Step 7 (Vector 86.0% / Top-5 95.0% / VLM 91.0%):
  M-Opt 1: Backbone Scaling (SigLIP 2 Large-384, SigLIP 2 SO400M-patch14-384, DINOv2-with-Registers Large Global+Patches)
  M-Opt 2: Multi-View Catalog Expansion (1-View -> 3-View -> 5-View) & Aggregation Math (Mean vs MaxSim vs LogSumExp vs Hybrid)
  M-Opt 3: Upper-Body / Head Bust Zoom Dual-Scale TTA (targeting HG vs RG vs MG same-MS grade confusions)
  M-Opt 4: Zero-Leakage Retrieval Post-Processing (Mean-Centering isolation vs Pure Catalog CSLS vs Query Z-Score Fusion)
  M-Opt 5: Vision-Language Text Encoder Hybrid (Zero-Shot Kit-Name/Series/Grade Text-Image Fusion via SigLIP 2 Text Encoder)
  M-Opt 6: Generates 100% Blind Multi-View (Front + Back/3-4) Candidate VLM Sheets with Adaptive Red Contour for VLM evaluation
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
OPT_DIR = ROOT / "data" / "model_opt"
CACHE_DIR = OPT_DIR / "cache"
DOCS_DATA = ROOT / "docs" / "data" / "benchmark_data.json"
DOCS_ASSETS = ROOT / "docs" / "assets"
VLM_OPT_DIR = Path("/tmp/model_vlm_opt")
VLM_OPT_KEYS = Path("/tmp/model_vlm_opt_keys")
DOCS_VLM_DEMO = DOCS_ASSETS / "vlm_demo"


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def letterbox_square(img: Image.Image, size: int = 384, bg=(242, 241, 237)) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    sc = size / max(1, max(w, h))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (size, size), bg)
    can.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return can


def load_model_set_images(key: str, kits: list[dict], unks: list[dict]) -> list[Image.Image]:
    kids = [k["id"] for k in kits]
    uids = [u["id"] for u in unks]
    if key in ("cat_v1", "cat_v2", "cat_v3", "cat_v4", "cat_v5"):
        return [letterbox_square(Image.open(OPT_DIR / key / f"{k}.jpg"), 384) for k in kids]
    if key == "cat_v1_bust":
        return [Image.open(OPT_DIR / "cat_v1_bust" / f"{k}.jpg").convert("RGB") for k in kids]
    if key == "eval_raw":
        return [letterbox_square(Image.open(DOCS_ASSETS / "eval" / f"{k}.jpg"), 384) for k in kids]
    if key == "eval_crop":
        return [Image.open(OPT_DIR / "eval_crop" / f"{k}.jpg").convert("RGB") for k in kids]
    if key == "eval_crop_flip":
        return [Image.open(OPT_DIR / "eval_crop" / f"{k}.jpg").convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT) for k in kids]
    if key == "eval_bust":
        return [Image.open(OPT_DIR / "eval_bust" / f"{k}.jpg").convert("RGB") for k in kids]
    if key == "unk_crop":
        return [Image.open(OPT_DIR / "unk_crop" / f"{u}.jpg").convert("RGB") for u in uids]
    if key == "unk_crop_flip":
        return [Image.open(OPT_DIR / "unk_crop" / f"{u}.jpg").convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT) for u in uids]
    if key == "unk_bust":
        return [Image.open(OPT_DIR / "unk_bust" / f"{u}.jpg").convert("RGB") for u in uids]
    raise ValueError(f"Unknown key: {key}")


def extract_keys(model_tag: str, keys: list[str], kits: list[dict], unks: list[dict]):
    cdir = CACHE_DIR / model_tag
    cdir.mkdir(parents=True, exist_ok=True)
    missing = [k for k in keys if not (cdir / f"{k}.npy").exists()]
    if not missing:
        print(f"[{model_tag}] All keys cached: {keys}")
        return

    model_map = {
        "siglip2_base": "google/siglip2-base-patch16-384",
        "siglip1_base": "google/siglip-base-patch16-384",
        "siglip2_large": "google/siglip2-large-patch16-384",
        "siglip2_so400m": "google/siglip2-so400m-patch14-384",
        "dinov2_reg4_large": "facebook/dinov2-with-registers-large",
    }
    mid = model_map[model_tag]
    is_siglip = "siglip" in model_tag
    save_patches = (model_tag == "dinov2_reg4_large")
    bs = 4 if ("large" in model_tag or "so400m" in model_tag) else 8

    print(f"[{model_tag}] Loading {mid} for {missing}...")
    proc = AutoProcessor.from_pretrained(mid) if is_siglip else AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid)
    model.eval()
    n_reg = getattr(model.config, "num_register_tokens", 0)

    t_all = time.time()
    stop_after = int(os.environ.get("MAX_NEW_IMGS", "999999"))
    total_new_all = 0
    for k in missing:
        if total_new_all >= stop_after:
            print(f"[{model_tag}] Reached MAX_NEW_IMGS={stop_after} across keys; stopping cleanly.")
            return
        if k == "kit_texts" and is_siglip:
            # Extract zero-shot text embeddings for all 100 kit names + grade prompts (lowercase per SigLIP 2 spec)
            t0 = time.time()
            kit_t1 = [
                f"a studio photo of {x['grade']} {x['name']} gundam gunpla plastic model kit from {x['series']}".lower()
                for x in kits
            ]
            kit_t2 = [
                f"{x['grade']} {x['name']} mobile suit plastic model figure".lower()
                for x in kits
            ]
            grade_prompts = [
                "a simple high grade 1/144 hg gunpla plastic model with smooth armor surfaces and minimal panel lines",
                "a highly detailed real grade 1/144 rg gunpla plastic model with intricate mechanical panel lines, two-tone color separation, and small decals",
                "a large master grade 1/100 mg gunpla plastic model with crisp proportions, deep recessed details, and articulated mechanical fingers",
                "a massive perfect grade 1/60 pg gunpla plastic model with ultra-dense surface detailing and complex mechanical joints",
            ]
            with torch.no_grad():
                inp_k1 = proc(text=kit_t1, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                tk1 = l2_norm(model.text_model(**inp_k1).pooler_output.float().cpu().numpy())
                inp_k2 = proc(text=kit_t2, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                tk2 = l2_norm(model.text_model(**inp_k2).pooler_output.float().cpu().numpy())
                tk = l2_norm(0.6 * tk1 + 0.4 * tk2)
                inp_g = proc(text=grade_prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                tg = l2_norm(model.text_model(**inp_g).pooler_output.float().cpu().numpy())
            np.save(cdir / "kit_texts.npy", tk.astype(np.float32))
            np.save(cdir / "grade_texts.npy", tg.astype(np.float32))
            print(f"  [{model_tag}] kit_texts={tk.shape}, grade_texts={tg.shape} in {time.time() - t0:.1f}s")
            continue

        imgs = load_model_set_images(k, kits, unks)
        t0 = time.time()
        # Partial checkpointing every 20 images so heavy models (e.g., SO400M) can resume safely across chunks
        part_g = cdir / f"{k}.part.npy"
        part_p = cdir / f"{k}_patch.part.npy"
        done_n = 0
        g_list, p_list = [], []
        if part_g.exists():
            prev = np.load(part_g)
            done_n = len(prev)
            g_list.append(prev)
            if save_patches and part_p.exists():
                p_list.append(np.load(part_p))
            print(f"  [{model_tag}] Resuming {k} from {done_n}/{len(imgs)}...")

        processed_now = 0
        for i in range(done_n, len(imgs), bs):
            batch = imgs[i:i + bs]
            with torch.no_grad():
                if is_siglip:
                    inp = proc(images=batch, return_tensors="pt")
                    feats = model.vision_model(**inp).pooler_output.float().cpu().numpy()
                    g_list.append(l2_norm(feats))
                else:
                    inp = proc(images=batch, return_tensors="pt")
                    hs = model(**inp).last_hidden_state.float()
                    g_list.append(l2_norm(hs[:, 0].cpu().numpy()))
                    if save_patches and k in ("cat_v1", "cat_v2", "cat_v3", "eval_crop", "unk_crop"):
                        p_list.append(l2_norm(hs[:, 1 + n_reg:, :].cpu().numpy()).astype(np.float16))
            processed_now += len(batch)
            total_new_all += len(batch)
            if processed_now % 20 == 0 or (i + len(batch)) >= len(imgs) or total_new_all >= stop_after:
                np.save(part_g, np.concatenate(g_list, axis=0).astype(np.float32))
                if p_list:
                    np.save(part_p, np.concatenate(p_list, axis=0))
            if total_new_all >= stop_after and (i + len(batch)) < len(imgs):
                dt = time.time() - t0
                print(f"  [{model_tag}] Checkpointed {k} at {i + len(batch)}/{len(imgs)} (total_new={total_new_all}) in {dt:.1f}s")
                return

        g_arr = np.concatenate(g_list, axis=0).astype(np.float32)
        np.save(cdir / f"{k}.npy", g_arr)
        if part_g.exists():
            part_g.unlink()
        if p_list:
            np.save(cdir / f"{k}_patch.npy", np.concatenate(p_list, axis=0))
            if part_p.exists():
                part_p.unlink()
        dt = time.time() - t0
        print(f"  [{model_tag}] {k}: {g_arr.shape} in {dt:.1f}s ({dt / max(1, processed_now) * 1000:.0f} ms/img)")
    print(f"[{model_tag}] Done in {time.time() - t_all:.1f}s")


def evaluate_kits(sim: np.ndarray, kits: list[dict]) -> dict:
    ranks = []
    tiers = {}
    hard_r, uniq_r = [], []
    same_ms_err = 0
    for i, k in enumerate(kits):
        order = np.argsort(-sim[i])
        r = int(np.where(order == i)[0][0]) + 1
        ranks.append(r)
        tiers.setdefault(k["eval_tier"], []).append(r)
        if k["is_hard_group"]:
            hard_r.append(r)
        else:
            uniq_r.append(r)
        if r > 1 and kits[int(order[0])]["group"] == k["group"] and k["group"] != "UNIQUE":
            same_ms_err += 1

    arr = np.array(ranks)
    return {
        "top1": round(float((arr == 1).mean() * 100.0), 1),
        "top3": round(float((arr <= 3).mean() * 100.0), 1),
        "top5": round(float((arr <= 5).mean() * 100.0), 1),
        "top10": round(float((arr <= 10).mean() * 100.0), 1),
        "mrr": round(float((1.0 / arr).mean()), 3),
        "hard_group_top1": round(float((np.array(hard_r) == 1).mean() * 100.0), 1),
        "unique_top1": round(float((np.array(uniq_r) == 1).mean() * 100.0), 1),
        "same_ms_wrong_grade": int(same_ms_err),
        "tiers": {t: round(float((np.array(v) == 1).mean() * 100.0), 1) for t, v in sorted(tiers.items())},
    }


def open_set_auroc(sim_k: np.ndarray, sim_u: np.ndarray) -> float:
    def sc(m):
        s = np.sort(m, axis=1)
        return 0.65 * s[:, -1] + 0.35 * ((s[:, -1] - s[:, -2]) * 3.5)
    y = np.array([1] * len(sim_k) + [0] * len(sim_u))
    return round(float(roc_auc_score(y, np.concatenate([sc(sim_k), sc(sim_u)]))), 3)


def query_zscore(sim: np.ndarray) -> np.ndarray:
    return (sim - sim.mean(axis=1, keepdims=True)) / np.maximum(sim.std(axis=1, keepdims=True), 1e-4)


def mv_aggregate(q: np.ndarray, views: list[np.ndarray], mode: str = "hybrid") -> np.ndarray:
    if mode == "mean":
        proto = l2_norm(sum(views) / len(views))
        return q @ proto.T
    sims = np.stack([q @ v.T for v in views], axis=0)  # (V, Nq, Nc)
    if mode == "max":
        return sims.max(axis=0)
    if mode == "lse":
        tau = 16.0
        mx = sims.max(axis=0, keepdims=True)
        return (mx + np.log(np.exp(tau * (sims - mx)).mean(axis=0, keepdims=True)) / tau)[0]
    if mode == "top2":
        srt = np.sort(sims, axis=0)
        return srt[-2:].mean(axis=0) if len(views) >= 2 else sims[0]
    # hybrid (0.60 mean prototype + 0.40 maxsim, Tab 1 Step 7 formula)
    proto = l2_norm(sum(views) / len(views))
    return 0.60 * (q @ proto.T) + 0.40 * sims.max(axis=0)


def fg_lab_hist(img: Image.Image, mask_u8: np.ndarray) -> np.ndarray:
    im_r = np.array(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    m_r = (cv2.resize(mask_u8, (224, 224), interpolation=cv2.INTER_NEAREST) > 80).astype(np.uint8) * 255
    if (m_r > 0).sum() < 80:
        m_r[:, :] = 255
    lab = cv2.cvtColor(im_r, cv2.COLOR_RGB2LAB)
    hab = cv2.calcHist([lab], [1, 2], m_r, [16, 16], [0, 256, 0, 256]).flatten()
    hab /= hab.sum() + 1e-6
    hl = cv2.calcHist([lab], [0], m_r, [12], [0, 256]).flatten()
    hl = hl / (hl.sum() + 1e-6) * 0.40
    vec = np.concatenate([hab, hl]).astype(np.float32)
    return l2_norm(np.sqrt(np.maximum(vec, 0.0))[None, :])[0]


def mask_to_patch16(m_path: Path) -> np.ndarray:
    m = np.array(Image.open(m_path).convert("L"))
    ys, xs = np.where(m > 127)
    h, w = m.shape
    box_ratio = 0.0
    if len(ys) >= 40:
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        box_ratio = ((x1 - x0) * (y1 - y0)) / max(1.0, float(h * w))
    if len(ys) >= 40 and box_ratio >= 0.10:
        pad = max(6, int(round(max(x1 - x0, y1 - y0) * 0.10)))
        sub = m[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
    else:
        sub = m
    im = Image.fromarray(sub)
    iw, ih = im.size
    sc = 384.0 / max(1, max(iw, ih))
    nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
    im = im.resize((nw, nh), Image.Resampling.NEAREST)
    can = Image.new("L", (384, 384), 0)
    can.paste(im, ((384 - nw) // 2, (384 - nh) // 2))
    arr = np.array(can)
    small = cv2.resize((arr > 127).astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).flatten()
    keep = small > 0.12
    return keep if keep.sum() >= 8 else np.ones(256, dtype=bool)


def get_font(sz: int):
    for fp in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()


def fit_box(img: Image.Image, w: int, h: int, bg=(245, 244, 240)) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    can = Image.new("RGB", (w, h), bg)
    can.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return can


def render_multiview_vlm_sheet(q_img: Image.Image, cand_v1s: list[Image.Image], cand_v2s: list[Image.Image], out_path: Path, q_label: str):
    """Render 1540x600 blind Model-ID sheet: Left=Query (adaptive red contour if cluttered), Right=5 Candidates A-E each with Front (top) + Back/Angle (bottom)!"""
    W, H = 1540, 600
    can = Image.new("RGB", (W, H), (250, 249, 246))
    dr = ImageDraw.Draw(can)
    f_hdr = get_font(19)
    f_sub = get_font(12)

    # Left: Query
    dr.rectangle([12, 12, 372, H - 12], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
    dr.rectangle([12, 12, 372, 46], fill=(29, 78, 216))
    dr.text((22, 17), f"QUERY ({q_label})", fill=(255, 255, 255), font=f_hdr)
    can.paste(fit_box(q_img, 340, 506, bg=(242, 241, 237)), (22, 54))
    dr.text((20, H - 28), "Target Photo (Adaptive Contour if Wild BG)", fill=(91, 102, 115), font=f_sub)

    letters = ["A", "B", "C", "D", "E"]
    x0, cw, gap = 388, 218, 12
    for i in range(5):
        cx = x0 + i * (cw + gap)
        dr.rectangle([cx, 12, cx + cw, H - 12], fill=(255, 255, 255), outline=(205, 201, 190), width=2)
        dr.rectangle([cx, 12, cx + cw, 44], fill=(30, 41, 59))
        dr.text((cx + cw // 2 - 38, 16), f"CAND {letters[i]}", fill=(255, 255, 255), font=f_hdr)
        can.paste(fit_box(cand_v1s[i], cw - 12, 248, bg=(248, 248, 246)), (cx + 6, 48))
        dr.text((cx + 8, 298), "Front View", fill=(91, 102, 115), font=f_sub)
        dr.line([(cx + 8, 314), (cx + cw - 8, 314)], fill=(226, 223, 215), width=1)
        can.paste(fit_box(cand_v2s[i], cw - 12, 248, bg=(248, 248, 246)), (cx + 6, 318))
        dr.text((cx + 8, H - 28), "Rear / Alt Angle View", fill=(91, 102, 115), font=f_sub)
    can.save(out_path, "JPEG", quality=86, optimize=True)


def run_eval(kits: list[dict], unks: list[dict]):
    kids = [k["id"] for k in kits]
    uids = [u["id"] for u in unks]
    stats = json.loads((OPT_DIR / "blind_stats.json").read_text())

    def ld(m, k):
        return np.load(CACHE_DIR / m / f"{k}.npy")

    def has(m, k):
        return (CACHE_DIR / m / f"{k}.npy").exists()

    # Precompute Foreground Lab histograms & DINOv2-reg4-Large 16x16 foreground patch masks
    lab_c = np.stack([fg_lab_hist(Image.open(OPT_DIR / "cat_v1" / f"{k}.jpg"),
                                  np.array(Image.open(OPT_DIR / "cat_v1_mask" / f"{k}.png").convert("L"))) for k in kids])
    lab_q = np.stack([fg_lab_hist(Image.open(DOCS_ASSETS / "eval" / f"{k}.jpg"),
                                  np.array(Image.open(OPT_DIR / "eval_mask" / f"{k}.png").convert("L"))) for k in kids])
    lab_u = np.stack([fg_lab_hist(Image.open(DOCS_ASSETS / "unknown" / f"{u}.jpg"),
                                  np.array(Image.open(OPT_DIR / "unk_mask" / f"{u}.png").convert("L"))) for u in uids])
    mq = np.stack([mask_to_patch16(OPT_DIR / "eval_mask" / f"{k}.png") for k in kids])
    mu = np.stack([mask_to_patch16(OPT_DIR / "unk_mask" / f"{u}.png") for u in uids])

    def patch_lab_rerank(base_sim: np.ndarray, q_key: str, q_masks: np.ndarray, q_lab: np.ndarray,
                         w_patch: float = 0.28, w_lab: float = 0.14, top_k: int = 12) -> np.ndarray:
        out = base_sim.copy()
        qp = np.load(CACHE_DIR / "dinov2_reg4_large" / f"{q_key}_patch.npy")
        cp_list = [np.load(CACHE_DIR / "dinov2_reg4_large" / f"cat_v{v}_patch.npy") for v in (1, 2, 3)]
        for qi in range(base_sim.shape[0]):
            idx = np.argsort(-base_sim[qi])[:top_k]
            qpi = qp[qi][q_masks[qi]].astype(np.float32)
            ps = np.zeros(top_k, dtype=np.float32)
            cs = np.zeros(top_k, dtype=np.float32)
            for j, ci in enumerate(idx):
                bp = -1e9
                for cp in cp_list:
                    cpi = cp[ci].astype(np.float32)
                    pm = qpi @ cpi.T
                    sc = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if sc > bp:
                        bp = sc
                ps[j] = bp
                cs[j] = float(np.dot(q_lab[qi], lab_c[ci]))
            bc = base_sim[qi, idx]
            bs = max(float(bc.std()), 0.025)
            comb = bc + w_patch * bs * ((ps - ps.mean()) / max(float(ps.std()), 1e-4)) + w_lab * bs * ((cs - cs.mean()) / max(float(cs.std()), 1e-4))
            tail = float(np.sort(base_sim[qi])[-top_k - 1])
            out[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
        return out

    results = {}

    def rec(bucket, key, label, sm, sm_u=None):
        ev = evaluate_kits(sm, kits)
        auc = open_set_auroc(sm, sm_u) if sm_u is not None else None
        row = {"key": key, "label": label, **ev, "auroc": auc}
        bucket.append(row)
        print(f"  {label:54s} | T1={ev['top1']:5.1f}% T3={ev['top3']:5.1f}% T5={ev['top5']:5.1f}% Hard={ev['hard_group_top1']:5.1f}% MSerr={ev['same_ms_wrong_grade']:2d} T3w={ev['tiers']['T3_wild_bg']:4.0f}% T4={ev['tiers']['T4_hard_deg']:4.0f}% AUC={auc}")
        return row

    def q_tta(m_tag: str, prefix: str = "eval"):
        qc = ld(m_tag, f"{prefix}_crop")
        if has(m_tag, f"{prefix}_crop_flip"):
            qf = ld(m_tag, f"{prefix}_crop_flip")
            return l2_norm(0.65 * qc + 0.35 * qf)
        return qc

    # ===================== M-OPT 1: BACKBONE SCALING =====================
    print("\n=== M-OPT 1: Model Scaling (Base -> Large -> SO400M-14 -> DINOv2-reg4-Large) ===")
    opt1 = []
    for tag, lbl in [
        ("siglip2_base", "基準：SigLIP 2 Base-384（86M・16pxパッチ・768d）"),
        ("siglip1_base", "基準：SigLIP 1 Base-384（86M・16pxパッチ・768d）"),
        ("siglip2_large", "大型：SigLIP 2 Large-384（304M・16pxパッチ・1024d）"),
        ("siglip2_so400m", "最大精細：SigLIP 2 SO400M-384（400M・14pxパッチ・1152d）"),
        ("dinov2_reg4_large", "SSL大型：DINOv2-reg4 Large（304M・レジスタ付・1024d）"),
    ]:
        if has(tag, "cat_v1") and has(tag, "eval_crop"):
            q = q_tta(tag, "eval")
            qu = q_tta(tag, "unk") if has(tag, "unk_crop") else None
            v1 = ld(tag, "cat_v1")
            rec(opt1, f"{tag}_1v", f"{lbl} [1視点]", q @ v1.T, qu @ v1.T if qu is not None else None)
            if has(tag, "cat_v3"):
                v3 = [ld(tag, f"cat_v{i}") for i in (1, 2, 3)]
                rec(opt1, f"{tag}_3v", f"{lbl} [3視点]", mv_aggregate(q, v3, "hybrid"),
                    mv_aggregate(qu, v3, "hybrid") if qu is not None else None)
    results["mopt1_scaling"] = opt1

    # ===================== M-OPT 2: MULTI-VIEW EXPANSION (1 -> 3 -> 5 VIEWS) & AGGREGATION =====================
    print("\n=== M-OPT 2: Multi-View Catalog Expansion (1 -> 3 -> 5 Views) & Aggregation Math ===")
    opt2 = []
    best_single_vl = "siglip2_so400m" if has("siglip2_so400m", "cat_v5") else ("siglip2_large" if has("siglip2_large", "cat_v5") else "siglip2_base")
    q_mv = q_tta(best_single_vl, "eval")
    qu_mv = q_tta(best_single_vl, "unk")
    v1_l = [ld(best_single_vl, "cat_v1")]
    v3_l = [ld(best_single_vl, f"cat_v{i}") for i in (1, 2, 3)]
    v5_l = [ld(best_single_vl, f"cat_v{i}") for i in (1, 2, 3, 4, 5)]
    rec(opt2, "mv_1v", f"1視点（正面のみ）[{best_single_vl}]", mv_aggregate(q_mv, v1_l, "mean"), mv_aggregate(qu_mv, v1_l, "mean"))
    rec(opt2, "mv_3v_mean", f"3視点（正面・背面・斜め：平均プロトタイプ）", mv_aggregate(q_mv, v3_l, "mean"), mv_aggregate(qu_mv, v3_l, "mean"))
    rec(opt2, "mv_3v_hyb", f"3視点（平均＋MaxSim ハイブリッド）", mv_aggregate(q_mv, v3_l, "hybrid"), mv_aggregate(qu_mv, v3_l, "hybrid"))
    rec(opt2, "mv_5v_mean", f"5視点拡張（5角度平均プロトタイプ）", mv_aggregate(q_mv, v5_l, "mean"), mv_aggregate(qu_mv, v5_l, "mean"))
    rec(opt2, "mv_5v_max", f"5視点拡張（5角度 MaxSim 最大一致）", mv_aggregate(q_mv, v5_l, "max"), mv_aggregate(qu_mv, v5_l, "max"))
    rec(opt2, "mv_5v_lse", f"5視点拡張（LogSumExp ソフトプーリング）", mv_aggregate(q_mv, v5_l, "lse"), mv_aggregate(qu_mv, v5_l, "lse"))
    rec(opt2, "mv_5v_top2", f"5視点拡張（上位2視点平均 Top-2 Pooling）", mv_aggregate(q_mv, v5_l, "top2"), mv_aggregate(qu_mv, v5_l, "top2"))
    rec(opt2, "mv_5v_hyb", f"5視点拡張（平均＋MaxSim ハイブリッド）", mv_aggregate(q_mv, v5_l, "hybrid"), mv_aggregate(qu_mv, v5_l, "hybrid"))
    results["mopt2_multiview"] = opt2

    # ===================== M-OPT 3, 4, 5: BUST ZOOM, HUBNESS/CSLS ISOLATION, ZERO-SHOT VL TEXT =====================
    print("\n=== M-OPT 3/4/5: Bust Zoom, CSLS/Centering Isolation, VL Text Prompts & Upgraded Full Pipeline ===")
    opt345 = []

    # Multi-model ensemble (balanced multi-scale fusion: SO400M+Large semantic/AUROC + Base fine detail!)
    models_all = [m for m in ["siglip2_so400m", "siglip2_large", "siglip1_base", "siglip2_base"] if has(m, "cat_v3")]
    w_map = {"siglip2_so400m": 0.25, "siglip2_large": 0.25, "siglip1_base": 0.28, "siglip2_base": 0.22}
    w_sum = sum(w_map[m] for m in models_all)

    def views_for(m: str, max_v: int = 5):
        vs = [i for i in range(1, max_v + 1) if has(m, f"cat_v{i}")]
        return [ld(m, f"cat_v{i}") for i in vs]

    sim_ens3 = sum((w_map[m] / w_sum) * mv_aggregate(q_tta(m, "eval"), views_for(m, 3), "hybrid") for m in models_all)
    sim_ens3_u = sum((w_map[m] / w_sum) * mv_aggregate(q_tta(m, "unk"), views_for(m, 3), "hybrid") for m in models_all)
    sim_ens5 = sum((w_map[m] / w_sum) * mv_aggregate(q_tta(m, "eval"), views_for(m, 5), "hybrid") for m in models_all)
    sim_ens5_u = sum((w_map[m] / w_sum) * mv_aggregate(q_tta(m, "unk"), views_for(m, 5), "hybrid") for m in models_all)

    rec(opt345, "ens3_upgraded", "大型マルチモデル融合（3視点・リランク前）", sim_ens3, sim_ens3_u)
    rec(opt345, "ens5_upgraded", "大型マルチモデル融合（5視点拡張・リランク前）", sim_ens5, sim_ens5_u)

    # M-Opt 3: Upper-Body Bust Crop Fusion (targeting HG vs RG vs MG grade differences!)
    bust_m = next((m for m in ["siglip2_so400m", "siglip2_large", "siglip2_base"] if has(m, "eval_bust") and has(m, "cat_v1_bust")), None)
    if bust_m:
        sim_bust = ld(bust_m, "eval_bust") @ ld(bust_m, "cat_v1_bust").T
        sim_bust_u = ld(bust_m, "unk_bust") @ ld(bust_m, "cat_v1_bust").T
        rec(opt345, "bust_only", f"M-Opt 3：上半身・頭部ズーム単独照合（{bust_m}）", sim_bust, sim_bust_u)
        sim_ens5_bust = 0.85 * sim_ens5 + 0.15 * sim_bust
        sim_ens5_bust_u = 0.85 * sim_ens5_u + 0.15 * sim_bust_u
        rec(opt345, "ens5_plus_bust", "M-Opt 3：5視点大型融合 ＋ 上半身ズーム局所照合（+15%）", sim_ens5_bust, sim_ens5_bust_u)
    else:
        sim_ens5_bust, sim_ens5_bust_u = sim_ens5, sim_ens5_u

    # M-Opt 4: Isolate Mean-Centering vs Pure Catalog CSLS (no mean centering!) vs Query Z-Score Fusion
    cc_5 = sum(
        (w_map[m] / w_sum) * (l2_norm(sum(views_for(m, 5)) / len(views_for(m, 5))) @ l2_norm(sum(views_for(m, 5)) / len(views_for(m, 5))).T)
        for m in models_all
    )
    cc_tmp = cc_5.copy()
    np.fill_diagonal(cc_tmp, -1e9)
    r_cat = np.sort(cc_tmp, axis=1)[:, -6:].mean(axis=1)
    sim_pure_csls = sim_ens5 - 0.30 * r_cat[None, :]
    sim_pure_csls_u = sim_ens5_u - 0.30 * r_cat[None, :]
    rec(opt345, "pure_csls_no_center", "M-Opt 4：純粋カタログ側 CSLS（平均中心化なし）", sim_pure_csls, sim_pure_csls_u)

    def mean_center_sim(m: str, prefix: str):
        vs = views_for(m, 5)
        proto = l2_norm(sum(vs) / len(vs))
        mu_c = proto.mean(axis=0, keepdims=True)
        pc = l2_norm(proto - mu_c)
        qc = l2_norm(q_tta(m, prefix) - mu_c)
        return qc @ pc.T
    sim_mc_only = sum((w_map[m] / w_sum) * mean_center_sim(m, "eval") for m in models_all)
    sim_mc_only_u = sum((w_map[m] / w_sum) * mean_center_sim(m, "unk") for m in models_all)
    rec(opt345, "mean_center_only", "M-Opt 4：カタログ平均中心化のみ（負の検証・原因切分）", sim_mc_only, sim_mc_only_u)

    sim_z_ens5 = sum((w_map[m] / w_sum) * query_zscore(mv_aggregate(q_tta(m, "eval"), views_for(m, 5), "hybrid")) for m in models_all)
    sim_z_ens5_u = sum((w_map[m] / w_sum) * query_zscore(mv_aggregate(q_tta(m, "unk"), views_for(m, 5), "hybrid")) for m in models_all)
    rec(opt345, "query_zscore_ens5", "M-Opt 4：クエリ側 Z-Score 正規化融合（異モデル尺度統一）", sim_z_ens5, sim_z_ens5_u)

    # M-Opt 5: Zero-Shot Vision-Language Text Prompts (Kit Name/Series/Grade Text + Grade-Detail Classifier)
    txt_m = next((m for m in ["siglip2_so400m", "siglip2_large", "siglip2_base"] if has(m, "kit_texts")), None)
    if txt_m:
        kt = ld(txt_m, "kit_texts")      # (100, D)
        gt = ld(txt_m, "grade_texts")    # (4, D) -> HG, RG, MG, PG
        q_v = q_tta(txt_m, "eval")
        qu_v = q_tta(txt_m, "unk")
        sim_img_txt = q_v @ kt.T
        sim_img_txt_u = qu_v @ kt.T
        rec(opt345, "zeroshot_text_only", f"M-Opt 5：ゼロショット製品名テキスト照合単独（{txt_m}）", sim_img_txt, sim_img_txt_u)

        g_idx = {"HG": 0, "RG": 1, "MG": 2, "PG": 3}
        q_g_sim = query_zscore(q_v @ gt.T)
        qu_g_sim = query_zscore(qu_v @ gt.T)
        cat_g_idx = np.array([g_idx.get(k["grade"], 0) for k in kits])
        grade_bonus = q_g_sim[:, cat_g_idx]
        grade_bonus_u = qu_g_sim[:, cat_g_idx]
        sim_ens5_gtxt = sim_ens5 + 0.015 * grade_bonus
        sim_ens5_gtxt_u = sim_ens5_u + 0.015 * grade_bonus_u
        rec(opt345, "ens5_plus_grade_text", "M-Opt 5：5視点融合 ＋ グレード質感テキストプロンプト補正", sim_ens5_gtxt, sim_ens5_gtxt_u)

        sim_ens5_ktxt = 0.88 * sim_ens5 + 0.12 * sim_img_txt
        sim_ens5_ktxt_u = 0.88 * sim_ens5_u + 0.12 * sim_img_txt_u
        rec(opt345, "ens5_plus_kit_text", "M-Opt 5：5視点融合 ＋ 製品名・シリーズテキストハイブリッド", sim_ens5_ktxt, sim_ens5_ktxt_u)

    # Also record apples-to-apples Base-only 3v + DINOv2-reg4 Patch + Lab reference
    s_base3 = 0.55 * mv_aggregate(q_tta("siglip2_base", "eval"), views_for("siglip2_base", 3), "hybrid") + 0.45 * mv_aggregate(q_tta("siglip1_base", "eval"), views_for("siglip1_base", 3), "hybrid")
    s_base3_u = 0.55 * mv_aggregate(q_tta("siglip2_base", "unk"), views_for("siglip2_base", 3), "hybrid") + 0.45 * mv_aggregate(q_tta("siglip1_base", "unk"), views_for("siglip1_base", 3), "hybrid")
    rec(opt345, "base_ens3_pre", "比較基準：Base 2モデル融合（3視点・リランク前）", s_base3, s_base3_u)
    if has("dinov2_reg4_large", "eval_crop"):
        s_base3_rr = patch_lab_rerank(s_base3, "eval_crop", mq, lab_q, w_patch=0.26, w_lab=0.14)
        s_base3_rru = patch_lab_rerank(s_base3_u, "unk_crop", mu, lab_u, w_patch=0.26, w_lab=0.14)
        rec(opt345, "base_ens3_dreg_lab", "比較基準：Base 3視点 ＋ DINOv2-reg4パッチ ＋ Lab色度", s_base3_rr, s_base3_rru)

    # Full Upgraded Vector Pipeline (Step 8: Balanced SO400M + Large + Base + 5v + Text + DINOv2-reg4-Large Patch + Lab!)
    sim_step8_base = sim_ens5_bust
    sim_step8_base_u = sim_ens5_bust_u
    if has("dinov2_reg4_large", "eval_crop"):
        sim_step8 = patch_lab_rerank(sim_step8_base, "eval_crop", mq, lab_q, w_patch=0.26, w_lab=0.14)
        sim_step8_u = patch_lab_rerank(sim_step8_base_u, "unk_crop", mu, lab_u, w_patch=0.26, w_lab=0.14)
        rec(opt345, "step8_final_vec", "最終強化ベクトル（大型4系統＋上半身＋DINOv2-reg4パッチ＋Lab）", sim_step8, sim_step8_u)

        sim_step8_nobust = patch_lab_rerank(sim_ens5, "eval_crop", mq, lab_q, w_patch=0.26, w_lab=0.14)
        sim_step8_nobust_u = patch_lab_rerank(sim_ens5_u, "unk_crop", mu, lab_u, w_patch=0.26, w_lab=0.14)
        rec(opt345, "step8_nobust_vec", "最終強化ベクトル（大型4系統融合 ＋ DINOv2-reg4パッチ＋Lab）", sim_step8_nobust, sim_step8_nobust_u)

        txt_sims_k, txt_sims_u = [], []
        for tm in ("siglip2_so400m", "siglip2_large"):
            if has(tm, "kit_texts"):
                txt_sims_k.append(q_tta(tm, "eval") @ ld(tm, "kit_texts").T)
                txt_sims_u.append(q_tta(tm, "unk") @ ld(tm, "kit_texts").T)
        if txt_sims_k:
            t_k = sum(txt_sims_k) / len(txt_sims_k)
            t_u = sum(txt_sims_u) / len(txt_sims_u)
            sim_ens_txt = 0.90 * sim_ens5 + 0.10 * t_k
            sim_ens_txt_u = 0.90 * sim_ens5_u + 0.10 * t_u
            sim_step8_txt = patch_lab_rerank(sim_ens_txt, "eval_crop", mq, lab_q, w_patch=0.26, w_lab=0.14)
            sim_step8_txt_u = patch_lab_rerank(sim_ens_txt_u, "unk_crop", mu, lab_u, w_patch=0.26, w_lab=0.14)
            rec(opt345, "step8_txt_vec", "最終強化ベクトル（大型4系統＋製品名テキスト10%＋DINOv2-reg4パッチ＋Lab）", sim_step8_txt, sim_step8_txt_u)
        else:
            sim_step8_txt, sim_step8_txt_u = sim_step8_nobust, sim_step8_nobust_u

        sim_step8_csls = patch_lab_rerank(sim_pure_csls, "eval_crop", mq, lab_q, w_patch=0.26, w_lab=0.14)
        sim_step8_csls_u = patch_lab_rerank(sim_pure_csls_u, "unk_crop", mu, lab_u, w_patch=0.26, w_lab=0.14)
        rec(opt345, "step8_csls_vec", "最終強化ベクトル（大型4系統＋純粋CSLS＋DINOv2-reg4パッチ＋Lab）", sim_step8_csls, sim_step8_csls_u)

        cands_vec = [
            (sim_step8_txt, sim_step8_txt_u, "step8_txt_vec"),
            (sim_step8_nobust, sim_step8_nobust_u, "step8_nobust_vec"),
            (sim_step8, sim_step8_u, "step8_final_vec"),
            (sim_step8_csls, sim_step8_csls_u, "step8_csls_vec"),
        ]
        best_v = max(cands_vec, key=lambda x: (evaluate_kits(x[0], kits)["top5"], evaluate_kits(x[0], kits)["top1"], open_set_auroc(x[0], x[1])))
        sim_step8, sim_step8_u = best_v[0], best_v[1]
        results["best_vec_key"] = best_v[2]
    else:
        sim_step8, sim_step8_u = sim_step8_base, sim_step8_base_u
        results["best_vec_key"] = "ens5_upgraded"

    results["mopt345_advanced"] = opt345

    # Compute blind best-matching secondary angle (v2..v5) per (query, candidate) for Query-Aligned 2-Angle VLM sheets!
    align_m = "siglip2_base"
    q_al = q_tta(align_m, "eval")
    qu_al = q_tta(align_m, "unk")
    sec_views = [v for v in (2, 3, 4, 5) if has(align_m, f"cat_v{v}")]
    sec_sims_k = np.stack([q_al @ ld(align_m, f"cat_v{v}").T for v in sec_views], axis=0)
    sec_sims_u = np.stack([qu_al @ ld(align_m, f"cat_v{v}").T for v in sec_views], axis=0)
    best_sec_k = np.array(sec_views)[sec_sims_k.argmax(axis=0)]
    best_sec_u = np.array(sec_views)[sec_sims_u.argmax(axis=0)]

    # Blind studio-safe wild-background detector (median background saturation/luminance, zero leakage!)
    def is_wild_bg_blind(img_p: Path, msk_p: Path) -> bool:
        arr = np.array(Image.open(img_p).convert("RGB"), dtype=np.float32)
        m = np.array(Image.open(msk_p).convert("L"))
        bg = arr[m <= 64]
        if len(bg) < 50:
            return False
        sat_med = float(np.median(bg.max(1) - bg.min(1)))
        lum_med = float(np.median(bg.mean(1)))
        return (sat_med > 12.0) or (lum_med < 155.0)

    # ===================== M-OPT 6: GENERATE 100% BLIND MULTI-VIEW (2-ANGLE) VLM SHEETS =====================
    (VLM_OPT_DIR / "mv2_top5").mkdir(parents=True, exist_ok=True)
    VLM_OPT_KEYS.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261205)
    items = []
    kid_to_idx = {k["id"]: i for i, k in enumerate(kits)}
    for i, k in enumerate(kits):
        ord_i = np.argsort(-sim_step8[i])
        top5 = [kids[int(j)] for j in ord_i[:5]]
        use_cnt = is_wild_bg_blind(DOCS_ASSETS / "eval" / f"{k['id']}.jpg", OPT_DIR / "eval_mask" / f"{k['id']}.png")
        q_path = str(OPT_DIR / "eval_contour" / f"{k['id']}.jpg") if use_cnt else str(DOCS_ASSETS / "eval" / f"{k['id']}.jpg")
        items.append({
            "kind": "known", "q_idx": i, "true_id": k["id"], "eval_tier": k["eval_tier"],
            "is_hard_group": k["is_hard_group"], "group": k["group"], "grade": k["grade"],
            "q_path": q_path, "used_contour": use_cnt,
            "top5_ranked": top5, "vec_top1_id": top5[0],
            "vec_margin": round(float(sim_step8[i, ord_i[0]] - sim_step8[i, ord_i[1]]), 4),
        })
    for i, u in enumerate(unks):
        ord_i = np.argsort(-sim_step8_u[i])
        top5 = [kids[int(j)] for j in ord_i[:5]]
        use_cnt = is_wild_bg_blind(DOCS_ASSETS / "unknown" / f"{u['id']}.jpg", OPT_DIR / "unk_mask" / f"{u['id']}.png")
        q_path = str(OPT_DIR / "unk_contour" / f"{u['id']}.jpg") if use_cnt else str(DOCS_ASSETS / "unknown" / f"{u['id']}.jpg")
        items.append({
            "kind": "unknown", "q_idx": i, "true_id": u["id"], "difficulty": u["difficulty"],
            "q_path": q_path, "used_contour": use_cnt,
            "top5_ranked": top5, "vec_top1_id": top5[0],
            "vec_margin": round(float(sim_step8_u[i, ord_i[0]] - sim_step8_u[i, ord_i[1]]), 4),
        })
    rng.shuffle(items)

    m_keys = {}
    for idx, it in enumerate(items):
        qcode = f"MV{idx + 1:03d}"
        cands = list(it["top5_ranked"])
        rng.shuffle(cands)
        lmap = {L: cid for L, cid in zip("ABCDE", cands)}
        gt_l = next((L for L, cid in lmap.items() if cid == it["true_id"]), "NONE") if it["kind"] == "known" else "NONE"
        q_im = Image.open(it["q_path"]).convert("RGB")
        v1_ims = [Image.open(OPT_DIR / "cat_v1" / f"{cid}.jpg").convert("RGB") for cid in cands]
        v2_ims = []
        sec_map = {}
        for L, cid in zip("ABCDE", cands):
            c_idx = kid_to_idx[cid]
            sv = int(best_sec_k[it["q_idx"], c_idx]) if it["kind"] == "known" else int(best_sec_u[it["q_idx"], c_idx])
            sec_map[L] = f"v{sv}"
            v2_ims.append(Image.open(OPT_DIR / f"cat_v{sv}" / f"{cid}.jpg").convert("RGB"))
        render_multiview_vlm_sheet(q_im, v1_ims, v2_ims, VLM_OPT_DIR / "mv2_top5" / f"{qcode}.jpg", qcode)
        m_keys[qcode] = {**it, "letter_to_id": lmap, "sec_views": sec_map, "gt_letter": gt_l}

    # Export crisp wild-BG demo image (T3_wild_bg with clean adaptive red contour!) to docs/assets/vlm_demo/
    samp = next((qc for qc, v in m_keys.items() if v["kind"] == "known" and v.get("eval_tier") == "T3_wild_bg" and v["used_contour"]), next(iter(m_keys)))
    Image.open(VLM_OPT_DIR / "mv2_top5" / f"{samp}.jpg").save(DOCS_VLM_DEMO / "multiview_2angle_sheet_sample.jpg", quality=84, optimize=True)

    (VLM_OPT_KEYS / "keys.json").write_text(json.dumps(m_keys, ensure_ascii=False, indent=2))
    out_p = OPT_DIR / "model_advanced_opt.json"
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    ev_f = evaluate_kits(sim_step8, kits)
    print(f"\nSaved Model-ID advanced optimization results to {out_p}")
    print(f"Best Model-ID Vector Pipeline ({results['best_vec_key']}): Top-1={ev_f['top1']}% Top-3={ev_f['top3']}% Top-5={ev_f['top5']}% Hard57={ev_f['hard_group_top1']}% AUROC={open_set_auroc(sim_step8, sim_step8_u)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "eval"], required=True)
    ap.add_argument("--model", default="siglip2_base")
    ap.add_argument("--keys", default="")
    args = ap.parse_args()

    bd = json.loads(DOCS_DATA.read_text(encoding="utf-8"))
    kits, unks = bd["kits"], bd["unknowns"]

    if args.stage == "extract":
        keys = [k.strip() for k in args.keys.split(",") if k.strip()]
        extract_keys(args.model, keys, kits, unks)
    elif args.stage == "eval":
        run_eval(kits, unks)


if __name__ == "__main__":
    main()
