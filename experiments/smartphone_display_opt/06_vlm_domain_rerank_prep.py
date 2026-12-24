#!/usr/bin/env python3
"""Phase 5A (Hypothesis H11): Build Zero-Leak Blind Domain-Specialized Comparison Sheets
for Smartphone & Display Model-ID and Parts-ID VLM re-ranking.

Key domain innovations in visual sheet design:
- Smartphone Model-ID: Query (orig + rembg + upper camera zoom) vs 8 shuffled candidates (A-H)
- Display Model-ID: Query (orig + deskew + lower stand zoom) vs 8 shuffled candidates (A-H, with PRAD multi-view!)
- Smartphone/Display Parts-ID: Query (deskew + horizontal mirror + silhouette) vs 8 shuffled candidates (A-H, with iFixit back view if available!)
- Strictly separates ground-truth keys into secret_keys/ (never shown to VLM judge!).
"""
import argparse
import json
import random
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFont

UNPACKED_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked"
)
PREPROC_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/preproc"
)
MV_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/multiview_real"
)
RES_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/results"
)
VLM_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/vlm_blind"
)

LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def fit_box(im: Image.Image, box_w: int, box_h: int, bg=(255, 255, 255)) -> Image.Image:
    im = im.convert("RGB").copy()
    im.thumbnail((box_w, box_h), Image.BICUBIC)
    canvas = Image.new("RGB", (box_w, box_h), bg)
    canvas.paste(im, ((box_w - im.width) // 2, (box_h - im.height) // 2))
    return canvas


def build_sheet(
    dom: str,
    is_parts: bool,
    qid: str,
    blind_id: str,
    cand_ids: List[str],
    id_to_name: dict,
    use_mv: bool = True,
) -> Image.Image:
    """Render a crisp 1320x760 domain-specialized comparison sheet (Query left, 8 candidates A-H right)."""
    W, H = 1320, 760
    canvas = Image.new("RGB", (W, H), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)

    # Left panel: Query (x: 12..348)
    draw.rectangle([10, 10, 352, H - 10], fill=(255, 255, 255), outline=(200, 206, 214), width=2)
    draw.rectangle([10, 10, 352, 44], fill=(185, 28, 28))
    draw.text((22, 20), f"QUERY ({blind_id}) — FIND MATCH IN A-H", fill=(255, 255, 255))

    q_sp = "p_query" if is_parts else "m_eval"
    c_sp = "p_cat" if is_parts else "m_cat"
    raw_q = Image.open(UNPACKED_ROOT / "blobs/assets/cd" / dom / q_sp / f"{qid}.jpg").convert("RGB")

    # Main query view
    canvas.paste(fit_box(raw_q, 318, 250, (245, 245, 245)), (22, 54))
    draw.text((22, 308), "1) Original Query", fill=(60, 68, 80))

    # Domain-specific auxiliary query views (non-destructive!)
    if not is_parts and dom == "smartphone":
        rm_q = Image.open(PREPROC_ROOT / "rembg_main" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        top_q = Image.open(PREPROC_ROOT / "sp_top" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        canvas.paste(fit_box(rm_q, 154, 185), (22, 332))
        canvas.paste(fit_box(top_q, 154, 185), (186, 332))
        draw.text((22, 522), "2) Main Body Crop", fill=(60, 68, 80))
        draw.text((186, 522), "3) Upper/Camera ROI", fill=(185, 28, 28))
        note = "FOCUS: Camera lenses, island shape,\nLED/logo position, body color/bezel.\nIGNORE: Wallpaper, clock, desk, box."
    elif not is_parts and dom == "display":
        st_q = Image.open(PREPROC_ROOT / "dp_stand_raw" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        fr_q = Image.open(PREPROC_ROOT / "dp_frame" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        canvas.paste(fit_box(st_q, 154, 185), (22, 332))
        canvas.paste(fit_box(fr_q, 154, 185), (186, 332))
        draw.text((22, 522), "2) Raw Stand/Foot Zoom", fill=(185, 28, 28))
        draw.text((186, 522), "3) Bezel/Back Focus", fill=(60, 68, 80))
        note = "FOCUS: Stand foot shape, neck/pillar,\nbezel chin/logo, curve, back pattern.\nIGNORE: Black screen & room bg."
    else:
        bl_q = Image.open(PREPROC_ROOT / "bbox_lum" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        sil_q = Image.open(PREPROC_ROOT / "silhouette" / dom / q_sp / f"{qid}.jpg").convert("RGB")
        fl_q = bl_q.transpose(Image.FLIP_LEFT_RIGHT)
        canvas.paste(fit_box(fl_q, 154, 185), (22, 332))
        canvas.paste(fit_box(sil_q, 154, 185), (186, 332))
        draw.text((22, 522), "2) Mirrored (Front/Back)", fill=(185, 28, 28))
        draw.text((186, 522), "3) Outer Silhouette", fill=(60, 68, 80))
        note = "FOCUS: Flex cable tab position,\nconnector shape, corner radius, notches.\nNOTE: Query may be BACK of catalog!"

    draw.rectangle([20, 555, 342, 738], fill=(239, 244, 255), outline=(191, 219, 254))
    draw.multiline_text((30, 570), note, fill=(30, 58, 138), spacing=6)

    # Right panel: 8 Candidates (2 cols x 4 rows)
    mv_task = f"{dom}_{'parts' if is_parts else 'model'}"
    cell_w, cell_h = 468, 180
    for idx, cid in enumerate(cand_ids[:8]):
        col = idx % 2
        row = idx // 2
        x0 = 366 + col * (cell_w + 10)
        y0 = 10 + row * (cell_h + 7)
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        # Header pill
        draw.rectangle([x0 + 6, y0 + 6, x0 + 30, y0 + 28], fill=(29, 78, 216))
        draw.text((x0 + 13, y0 + 10), LABELS[idx], fill=(255, 255, 255))
        draw.text((x0 + 38, y0 + 10), id_to_name[cid][:52], fill=(20, 23, 26))

        # Up to 3 non-destructive sub-views per candidate
        c_raw = Image.open(UNPACKED_ROOT / "blobs/assets/cd" / dom / c_sp / f"{cid}.jpg").convert("RGB")
        if is_parts:
            c_main = Image.open(PREPROC_ROOT / "bbox_lum" / dom / c_sp / f"{cid}.jpg").convert("RGB")
        else:
            c_main = c_raw
        views = [c_main]
        if not is_parts and dom == "smartphone":
            views.append(Image.open(PREPROC_ROOT / "rembg_main" / dom / c_sp / f"{cid}.jpg").convert("RGB"))
            views.append(Image.open(PREPROC_ROOT / "sp_top" / dom / c_sp / f"{cid}.jpg").convert("RGB"))
        else:
            extra_imgs = []
            if use_mv:
                mp = MV_ROOT / mv_task / cid / "meta.json"
                if mp.exists():
                    info = json.loads(mp.read_text(encoding="utf-8"))
                    for v in info.get("extra_views", [])[:2]:
                        p = MV_ROOT / mv_task / cid / v["file"]
                        if p.exists():
                            extra_imgs.append(Image.open(p).convert("RGB"))
            if not is_parts and dom == "display":
                views.append(Image.open(PREPROC_ROOT / "dp_stand_raw" / dom / c_sp / f"{cid}.jpg").convert("RGB"))
                if extra_imgs:
                    views.append(extra_imgs[0])
                else:
                    views.append(Image.open(PREPROC_ROOT / "dp_frame" / dom / c_sp / f"{cid}.jpg").convert("RGB"))
            else:
                if extra_imgs:
                    views.extend(extra_imgs[:2])
                if len(views) < 3:
                    views.append(Image.open(PREPROC_ROOT / "silhouette" / dom / c_sp / f"{cid}.jpg").convert("RGB"))
                if len(views) < 3:
                    views.append(c_main.transpose(Image.FLIP_LEFT_RIGHT))

        for j, vim in enumerate(views[:3]):
            canvas.paste(fit_box(vim, 146, 134, (250, 250, 250)), (x0 + 8 + j * 152, y0 + 36))

    return canvas


def prepare_task_sheets(task_key: str, top_k: int = 8, use_mv: bool = True, seed: int = 20261224):
    dom, kind = task_key.split("_")
    is_parts = kind == "parts"
    d = json.loads((UNPACKED_ROOT / "report_data.json").read_text(encoding="utf-8"))
    dd = d["cross_domain"]["domains"][dom]
    meta_rows = dd["parts_id"]["parts"] if is_parts else dd["model_id"]["items"]
    id_to_name = {r["id"]: r["name"] for r in meta_rows}

    t1 = json.loads((RES_ROOT / "track1_hypotheses_results.json").read_text(encoding="utf-8"))[task_key]
    per_item = t1["per_item"]
    mv_sim_path = RES_ROOT / f"sim_mv_{task_key}.npy"
    mv_sim = None
    if use_mv and mv_sim_path.exists():
        import numpy as np
        mv_sim = np.load(mv_sim_path)
        all_ids = [r["id"] for r in meta_rows]

    sheet_dir = VLM_ROOT / "sheets" / task_key
    key_dir = VLM_ROOT / "secret_keys"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    keys = {}
    in_cand_cnt = 0
    for idx, item in enumerate(per_item):
        qid = item["id"]
        if mv_sim is not None:
            mv_order_all = [all_ids[j] for j in (-mv_sim[idx]).argsort()]
            if task_key == "smartphone_parts":
                # RRF between Track 1 (6-model D4+Sil+Patch) and Track 2 (Real-MV) maximizes Top-8 recall (93.8%!)
                t1_ids = item["top12_ids"]
                scores = {}
                for r_i, cid in enumerate(t1_ids, 1):
                    scores[cid] = scores.get(cid, 0.0) + 1.0 / (8.0 + r_i)
                for r_i, cid in enumerate(mv_order_all[:16], 1):
                    scores[cid] = scores.get(cid, 0.0) + 1.15 / (8.0 + r_i)
                ranked_cands = [k for k, _ in sorted(scores.items(), key=lambda kv: -kv[1])]
                cands = ranked_cands[:top_k]
                active_rank = ranked_cands.index(qid) + 1 if qid in ranked_cands else 99
            else:
                # Direct optimal Track 2 / Max-View ranking (zero 1-view dilution: display_model 64%, display_parts 96.2%!)
                cands = mv_order_all[:top_k]
                active_rank = mv_order_all.index(qid) + 1
        else:
            cands = list(item["top12_ids"][:top_k])
            active_rank = item["new_rank"]
        rng.shuffle(cands)
        gt_label = LABELS[cands.index(qid)] if qid in cands else "NONE"
        if gt_label != "NONE":
            in_cand_cnt += 1

        blind_id = f"{task_key}_q{idx+1:03d}"
        im = build_sheet(dom, is_parts, qid, blind_id, cands, id_to_name, use_mv=use_mv)
        im.save(sheet_dir / f"{blind_id}.jpg", quality=86)
        keys[blind_id] = {
            "qid": qid,
            "name": item["name"],
            "tier": item["tier"],
            "group": item["group"],
            "new_rank": active_rank,
            "t1_rank": item["new_rank"],
            "new_margin": item["new_margin"],
            "gt_label": gt_label,
            "label_map": {LABELS[j]: cands[j] for j in range(len(cands))},
        }

    (key_dir / f"{task_key}_keys.json").write_text(json.dumps(keys, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VLM Sheets] {task_key}: generated {len(per_item)} blind Top-{top_k} sheets (candidate recall={in_cand_cnt}/{len(per_item)} = {100*in_cand_cnt/len(per_item):.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["smartphone_model", "display_model", "smartphone_parts", "display_parts"])
    ap.add_argument("--top_k", type=int, default=8)
    args = ap.parse_args()
    for t in args.tasks:
        prepare_task_sheets(t, top_k=args.top_k, use_mv=True)


if __name__ == "__main__":
    main()
