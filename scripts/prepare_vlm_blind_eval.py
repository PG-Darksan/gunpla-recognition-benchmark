#!/usr/bin/env python3
"""
Generate 100% blind, zero-leakage visual evaluation sheets for VLM benchmarking:
  1) Pattern C (Vector Retrieval Top-5 + VLM 2nd-Stage Verification):
     120 shuffled sheets (100 known eval queries + 20 out-of-catalog unknowns),
     each showing Query + 5 shuffled Top-5 catalog candidates labeled ONLY A..E
     (Front + Back views, zero kit names, zero scores, zero rank order).
  2) Direct 100-Catalog VLM Matching (No Vector Retrieval):
     4 crisp 5x5 gallery grids covering all 100 catalog kits in shuffled order (#01..#100)
     + 25 query batch sheets (4 shuffled raw eval queries per sheet, E001..E100).

Answer keys are saved separately in /tmp/vlm_secret_keys/keys.json.
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "embeddings_cache"

OUT_PC = Path("/tmp/vlm_blind/pattern_c")
OUT_DIRECT = Path("/tmp/vlm_blind/direct_100")
OUT_KEYS = Path("/tmp/vlm_secret_keys")
for d in (OUT_PC, OUT_DIRECT, OUT_KEYS):
    d.mkdir(parents=True, exist_ok=True)


def get_font(size: int):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_box(img: Image.Image, w: int, h: int, bg=(245, 244, 240)) -> Image.Image:
    im = img.convert("RGB")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def l2_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def compute_step7_top5_all():
    """Recompute exact Step 7 similarity matrices for both 100 Knowns and 20 Unknowns."""
    meta = json.loads((DATA_DIR / "dataset_meta.json").read_text())
    cat_meta, unk_meta = meta["catalog"], meta["unknown"]
    ids = [m["id"] for m in cat_meta]
    uids = [u["id"] for u in unk_meta]

    s1 = {p.stem: np.load(p) for p in (CACHE_DIR / "siglip_parts").glob("*.npy")}
    s2 = {p.stem: np.load(p) for p in (CACHE_DIR / "siglip2_parts").glob("*.npy")}
    dbp = {p.stem[:-2]: np.load(p) for p in (CACHE_DIR / "dinov2b_parts").glob("*_p.npy")}

    c2_m = l2_norm((s2["c1_raw"] + s2["c2_raw"] + s2["c3_raw"]) / 3.0)
    c1_m = l2_norm((s1["c1_raw"] + s1["c2_raw"] + s1["c3_raw"]) / 3.0)

    q2 = l2_norm(0.35 * s2["q_raw"] + 0.35 * s2["q_crop"] + 0.20 * s2["q_crop_f"] + 0.10 * s2["q_crop_u"])
    q1 = l2_norm(0.65 * s1["q_crop"] + 0.35 * s1["q_crop_f"])
    u2 = l2_norm(0.35 * s2["u_raw"] + 0.35 * s2["u_crop"] + 0.20 * s2["u_crop_f"] + 0.10 * s2["u_crop_u"])
    u1 = l2_norm(0.65 * s1["u_crop"] + 0.35 * s1["u_crop_f"])

    sim_k = 0.55 * (q2 @ c2_m.T) + 0.45 * (q1 @ c1_m.T)
    sim_u = 0.55 * (u2 @ c2_m.T) + 0.45 * (u1 @ c1_m.T)

    def fg_masks(folder, id_list):
        ms = []
        for kid in id_list:
            m = np.array(Image.open(folder / f"{kid}_mask.png").convert("L").resize((16, 16), Image.BILINEAR))
            fg = (m > 30).reshape(-1)
            if fg.sum() < 12:
                fg = np.ones(256, dtype=bool)
            ms.append(fg)
        return np.stack(ms)

    def fg_lab(folder, id_list):
        hs = []
        for kid in id_list:
            im = Image.open(folder / f"{kid}.jpg").convert("RGB").resize((224, 224))
            msk = (np.array(Image.open(folder / f"{kid}_mask.png").convert("L").resize((224, 224))) > 60).astype(np.uint8) * 255
            lab = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2LAB)
            hab = cv2.calcHist([lab], [1, 2], msk, [16, 16], [0, 256, 0, 256]).flatten()
            hab /= hab.sum() + 1e-6
            hl = cv2.calcHist([lab], [0], msk, [12], [0, 256]).flatten()
            hl = hl / (hl.sum() + 1e-6) * 0.35
            hs.append(np.concatenate([hab, hl]).astype(np.float32))
        return l2_norm(np.sqrt(np.maximum(np.stack(hs), 0.0)))

    mq, mu = fg_masks(DATA_DIR / "nobg_eval", ids), fg_masks(DATA_DIR / "nobg_unknown", uids)
    m1, m2, m3 = fg_masks(DATA_DIR / "nobg_v1", ids), fg_masks(DATA_DIR / "nobg_v2", ids), fg_masks(DATA_DIR / "nobg_v3", ids)
    lq, lu = fg_lab(DATA_DIR / "nobg_eval", ids), fg_lab(DATA_DIR / "nobg_unknown", uids)
    l1, l2, l3 = fg_lab(DATA_DIR / "nobg_v1", ids), fg_lab(DATA_DIR / "nobg_v2", ids), fg_lab(DATA_DIR / "nobg_v3", ids)

    cps = [dbp["c1_nb"], dbp["c2_nb"], dbp["c3_nb"]]
    cms = [m1, m2, m3]
    cls = [l1, l2, l3]

    def rerank(base, qp_arr, qm_arr, ql_arr):
        out = base.copy()
        for qi in range(base.shape[0]):
            idx = np.argsort(-base[qi])[:12]
            qpi = qp_arr[qi][qm_arr[qi]].astype(np.float32)
            ps, cs = np.zeros(12), np.zeros(12)
            for j, ci in enumerate(idx):
                bp, bc = -1e9, -1e9
                for vi in range(3):
                    cpi = cps[vi][ci][cms[vi][ci]].astype(np.float32)
                    pm = qpi @ cpi.T
                    p = 0.70 * float(pm.max(axis=1).mean()) + 0.30 * float(pm.max(axis=0).mean())
                    if p > bp:
                        bp = p
                    c = float(np.dot(ql_arr[qi], cls[vi][ci]))
                    if c > bc:
                        bc = c
                ps[j], cs[j] = bp, bc
            bc0 = base[qi, idx]
            bs = max(float(bc0.std()), 0.03)
            pz = (ps - ps.mean()) / max(float(ps.std()), 1e-4)
            cz = (cs - cs.mean()) / max(float(cs.std()), 1e-4)
            comb = bc0 + 0.32 * bs * pz + 0.14 * bs * cz
            tail = float(np.sort(base[qi])[-13])
            out[qi, idx] = comb + max(0.0, (tail + 1e-4) - float(comb.min()))
        return out

    sim_k_rr = rerank(sim_k, dbp["q_nb"], mq, lq)
    sim_u_rr = rerank(sim_u, dbp["u_nb"], mu, lu)
    return cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k, sim_u


def render_pattern_c_sheet(q_img_path: Path, cand_ids: list[str], out_path: Path, q_label: str):
    """Render 1580x580 crisp blind contact sheet: Left=Query, Right=5 candidates A..E (Front + Back)."""
    W, H = 1580, 580
    canvas = Image.new("RGB", (W, H), (250, 249, 246))
    draw = ImageDraw.Draw(canvas)
    f_hdr = get_font(22)
    f_sub = get_font(14)

    # Left: Query panel
    draw.rectangle([14, 14, 434, H - 14], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
    draw.rectangle([14, 14, 434, 52], fill=(29, 78, 216))
    draw.text((28, 21), f"QUERY ({q_label})", fill=(255, 255, 255), font=f_hdr)
    q_im = fit_box(Image.open(q_img_path), 400, 494, bg=(242, 241, 237))
    canvas.paste(q_im, (24, 62))

    # Right: 5 shuffled candidates A..E (Front + Back)
    letters = ["A", "B", "C", "D", "E"]
    x0 = 452
    card_w = 214
    gap = 12
    for i, cid in enumerate(cand_ids):
        cx = x0 + i * (card_w + gap)
        draw.rectangle([cx, 14, cx + card_w, H - 14], fill=(255, 255, 255), outline=(205, 201, 190), width=2)
        draw.rectangle([cx, 14, cx + card_w, 50], fill=(30, 41, 59))
        draw.text((cx + card_w // 2 - 42, 19), f"CAND {letters[i]}", fill=(255, 255, 255), font=f_hdr)

        im_f = fit_box(Image.open(DATA_DIR / "catalog_v1" / f"{cid}.jpg"), card_w - 12, 300, bg=(246, 246, 244))
        canvas.paste(im_f, (cx + 6, 56))
        draw.text((cx + 10, 358), "Front", fill=(91, 102, 115), font=f_sub)

        im_b = fit_box(Image.open(DATA_DIR / "catalog_v2" / f"{cid}.jpg"), card_w - 12, 180, bg=(246, 246, 244))
        canvas.paste(im_b, (cx + 6, 378))
        draw.text((cx + 10, 540), "Back", fill=(91, 102, 115), font=f_sub)

    canvas.save(out_path, "JPEG", quality=88, optimize=True)


def render_direct_100_assets(cat_meta: list[dict], rng: random.Random):
    """Build 4 shuffled 5x5 catalog grids (#01..#100) + 25 shuffled 2x2 query batch sheets (E001..E100)."""
    f_tag = get_font(22)
    f_title = get_font(26)

    # Shuffled catalog numbering 1..100
    cat_order = [m["id"] for m in cat_meta]
    rng.shuffle(cat_order)
    num_to_kid = {f"{i+1:02d}" if i < 99 else "100": kid for i, kid in enumerate(cat_order)}
    kid_to_num = {v: k for k, v in num_to_kid.items()}

    # Render 4 catalog gallery sheets (25 kits each: 5x5)
    for g_idx in range(4):
        W, H = 1600, 1980
        canvas = Image.new("RGB", (W, H), (250, 249, 246))
        draw = ImageDraw.Draw(canvas)
        s_num, e_num = g_idx * 25 + 1, (g_idx + 1) * 25
        draw.rectangle([0, 0, W, 52], fill=(20, 23, 26))
        draw.text((20, 12), f"CATALOG GALLERY SHEET {g_idx+1}/4  (#{s_num:02d} - #{e_num:02d})", fill=(255, 255, 255), font=f_title)

        cell_w, cell_h = 304, 372
        gap_x, gap_y = 12, 12
        for local_i in range(25):
            r, c = divmod(local_i, 5)
            idx = g_idx * 25 + local_i
            num_str = f"{idx+1:02d}" if idx < 99 else "100"
            kid = cat_order[idx]
            x = 16 + c * (cell_w + gap_x)
            y = 64 + r * (cell_h + gap_y)
            draw.rectangle([x, y, x + cell_w, y + cell_h], fill=(255, 255, 255), outline=(210, 206, 198), width=2)
            im = fit_box(Image.open(DATA_DIR / "catalog_v1" / f"{kid}.jpg"), cell_w - 8, cell_h - 8, bg=(247, 247, 245))
            canvas.paste(im, (x + 4, y + 4))
            draw.rectangle([x + 4, y + 4, x + 76, y + 36], fill=(29, 78, 216))
            draw.text((x + 12, y + 7), f"#{num_str}", fill=(255, 255, 255), font=f_tag)

        canvas.save(OUT_DIRECT / f"CAT_{g_idx+1}.jpg", "JPEG", quality=86, optimize=True)

    # Shuffled 100 evaluation queries packed 4 per 2x2 sheet (E001..E100)
    eval_order = [m["id"] for m in cat_meta]
    rng.shuffle(eval_order)
    eval_key = {}
    for b_idx in range(25):
        W, H = 1360, 1360
        canvas = Image.new("RGB", (W, H), (245, 244, 240))
        draw = ImageDraw.Draw(canvas)
        cw, ch = 656, 656
        for local_i in range(4):
            r, c = divmod(local_i, 2)
            qi = b_idx * 4 + local_i
            ek = f"E{qi+1:03d}"
            kid = eval_order[qi]
            eval_key[ek] = {"kit_id": kid, "gt_num": kid_to_num[kid]}
            x = 16 + c * (cw + 16)
            y = 16 + r * (ch + 16)
            draw.rectangle([x, y, x + cw, y + ch], fill=(255, 255, 255), outline=(29, 78, 216), width=3)
            im = fit_box(Image.open(DATA_DIR / "eval_final" / f"{kid}.jpg"), cw - 12, ch - 48, bg=(240, 239, 234))
            canvas.paste(im, (x + 6, y + 42))
            draw.rectangle([x, y, x + cw, y + 38], fill=(29, 78, 216))
            draw.text((x + 14, y + 6), f"EVAL QUERY {ek}", fill=(255, 255, 255), font=f_tag)
        canvas.save(OUT_DIRECT / f"E_BATCH_{b_idx+1:02d}.jpg", "JPEG", quality=88, optimize=True)

    return num_to_kid, eval_key


def main():
    rng = random.Random(20261202)
    cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base = compute_step7_top5_all()
    cat_ids = [m["id"] for m in cat_meta]

    # Build 120 shuffled Pattern C items (100 known + 20 unknown)
    pc_items = []
    for i, m in enumerate(cat_meta):
        order = np.argsort(-sim_k_rr[i])[:5]
        s_base = np.sort(sim_k_base[i])
        pc_items.append({
            "kind": "known",
            "true_id": m["id"],
            "eval_tier": m["eval_tier"],
            "is_hard_group": m["is_hard_group"],
            "group": m["group"],
            "img_path": DATA_DIR / "eval_final" / f"{m['id']}.jpg",
            "top5_ordered": [cat_ids[int(c)] for c in order],
            "step7_top1_id": cat_ids[int(order[0])],
            "base_top1": round(float(s_base[-1]), 4),
            "base_margin": round(float(s_base[-1] - s_base[-2]), 4),
        })
    for i, u in enumerate(unk_meta):
        order = np.argsort(-sim_u_rr[i])[:5]
        s_base = np.sort(sim_u_base[i])
        pc_items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "difficulty": u["difficulty"],
            "img_path": DATA_DIR / "unknown_final" / f"{u['id']}.jpg",
            "top5_ordered": [cat_ids[int(c)] for c in order],
            "step7_top1_id": cat_ids[int(order[0])],
            "base_top1": round(float(s_base[-1]), 4),
            "base_margin": round(float(s_base[-1] - s_base[-2]), 4),
        })

    rng.shuffle(pc_items)
    letters = ["A", "B", "C", "D", "E"]
    pc_keys = {}
    for idx, item in enumerate(pc_items):
        q_code = f"Q{idx+1:03d}"
        cands = list(item["top5_ordered"])
        rng.shuffle(cands)
        letter_map = {letters[j]: cands[j] for j in range(5)}
        gt_letter = next((L for L, cid in letter_map.items() if cid == item["true_id"]), None)
        render_pattern_c_sheet(item["img_path"], cands, OUT_PC / f"{q_code}.jpg", q_code)
        pc_keys[q_code] = {
            "kind": item["kind"],
            "true_id": item["true_id"],
            "eval_tier": item.get("eval_tier"),
            "difficulty": item.get("difficulty"),
            "group": item.get("group"),
            "is_hard_group": item.get("is_hard_group", False),
            "letter_map": letter_map,
            "gt_letter": gt_letter,
            "step7_top1_id": item["step7_top1_id"],
            "step7_top1_letter": next(L for L, cid in letter_map.items() if cid == item["step7_top1_id"]),
            "base_top1": item["base_top1"],
            "base_margin": item["base_margin"],
        }

    num_to_kid, eval_key = render_direct_100_assets(cat_meta, rng)

    (OUT_KEYS / "keys.json").write_text(json.dumps({
        "pattern_c": pc_keys,
        "direct_100_catalog": num_to_kid,
        "direct_100_eval": eval_key,
    }, ensure_ascii=False, indent=2))

    k_in_top5 = sum(1 for v in pc_keys.values() if v["kind"] == "known" and v["gt_letter"] is not None)
    print(f"Generated 120 blind Pattern C sheets in {OUT_PC} (Known GT present in Top-5: {k_in_top5}/100)")
    print(f"Generated 4 catalog grids + 25 query batch sheets in {OUT_DIRECT}")
    print(f"Secret answer keys saved to {OUT_KEYS / 'keys.json'}")


if __name__ == "__main__":
    main()
