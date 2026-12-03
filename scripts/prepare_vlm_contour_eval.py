#!/usr/bin/env python3
"""
Generate 100% blind, freshly shuffled Pattern C sheets (100 known + 20 unknown = 120 sheets each)
for testing Contour-Emphasized + Surrounding Background visual prompting on Gemini Flash & Pro:
  1) contour_line:   Red silhouette contour overlay + 100% original surrounding background
  2) contour_dim_bg: Red silhouette contour + dimmed/softly blurred visible background
Answer keys are stored strictly in /tmp/vlm_contour_keys/keys.json (outside subagent access).
"""
import json
import random
from pathlib import Path
import numpy as np

from prepare_vlm_blind_eval import compute_step7_top5_all, render_pattern_c_sheet

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
CONTOUR_DIR = DATA_DIR / "contour_bg"
OUT_ROOT = Path("/tmp/vlm_contour_blind")
KEYS_DIR = Path("/tmp/vlm_contour_keys")
KEYS_DIR.mkdir(parents=True, exist_ok=True)


def build_variant_sheets(variant: str, seed: int, cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base):
    rng = random.Random(seed)
    cat_ids = [m["id"] for m in cat_meta]
    out_dir = OUT_ROOT / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for i, m in enumerate(cat_meta):
        order = np.argsort(-sim_k_rr[i])[:5]
        s_base = np.sort(sim_k_base[i])
        items.append({
            "kind": "known",
            "true_id": m["id"],
            "eval_tier": m["eval_tier"],
            "is_hard_group": m["is_hard_group"],
            "group": m["group"],
            "img_path": CONTOUR_DIR / f"eval_{variant}" / f"{m['id']}.jpg",
            "top5_ordered": [cat_ids[int(c)] for c in order],
            "step7_top1_id": cat_ids[int(order[0])],
            "base_top1": round(float(s_base[-1]), 4),
            "base_margin": round(float(s_base[-1] - s_base[-2]), 4),
        })
    for i, u in enumerate(unk_meta):
        order = np.argsort(-sim_u_rr[i])[:5]
        s_base = np.sort(sim_u_base[i])
        items.append({
            "kind": "unknown",
            "true_id": u["id"],
            "difficulty": u["difficulty"],
            "img_path": CONTOUR_DIR / f"unknown_{variant}" / f"{u['id']}.jpg",
            "top5_ordered": [cat_ids[int(c)] for c in order],
            "step7_top1_id": cat_ids[int(order[0])],
            "base_top1": round(float(s_base[-1]), 4),
            "base_margin": round(float(s_base[-1] - s_base[-2]), 4),
        })

    rng.shuffle(items)
    letters = ["A", "B", "C", "D", "E"]
    keys = {}
    sample_saved = False
    for idx, item in enumerate(items):
        q_code = f"Q{idx+1:03d}"
        cands = list(item["top5_ordered"])
        rng.shuffle(cands)
        letter_map = {letters[j]: cands[j] for j in range(5)}
        gt_letter = next((L for L, cid in letter_map.items() if cid == item["true_id"]), None)
        out_path = out_dir / f"{q_code}.jpg"
        render_pattern_c_sheet(item["img_path"], cands, out_path, q_code)
        keys[q_code] = {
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
        # Save one cluttered T3/T4 sample sheet for the HTML report demo
        if not sample_saved and item["kind"] == "known" and item["true_id"] == "K009":
            demo_dir = ROOT / "docs" / "assets" / "contour_demo"
            demo_dir.mkdir(parents=True, exist_ok=True)
            from PIL import Image
            im = Image.open(out_path)
            im.thumbnail((960, 400), Image.Resampling.LANCZOS)
            im.save(demo_dir / f"pattern_c_{variant}_sample.jpg", "JPEG", quality=85)
            sample_saved = True

    print(f"Generated 120 blind sheets for {variant} in {out_dir}")
    return keys


def main():
    cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base = compute_step7_top5_all()
    all_keys = {
        "contour_line": build_variant_sheets("contour_line", 202612031, cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base),
        "contour_dim_bg": build_variant_sheets("contour_dim_bg", 202612032, cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base),
    }
    (KEYS_DIR / "keys.json").write_text(json.dumps(all_keys, ensure_ascii=False, indent=2))
    print(f"Saved secret keys to {KEYS_DIR / 'keys.json'}")


if __name__ == "__main__":
    main()
