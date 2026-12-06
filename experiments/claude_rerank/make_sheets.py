#!/usr/bin/env python3
"""Build anonymised contact sheets for the Claude re-ranking experiment.

Candidates per query come only from the *published* Step 7 output
(docs/data/benchmark_data.json -> kits[].af_top3) plus the catalog's own metadata:
    candidates = published top-3  ∪  other kits of the same mobile-suit group as the top-1
(groups such as RX-78-2 / ZAKU-II / WING are catalog metadata, available at inference time).
That set contains the true kit for 96/100 queries (published top-3 alone: 94/100).

Each sheet: QUERY photo on the left, candidates A, B, C, ... on the right, each shown with
the three registered catalog views (v1 front, v2 back, v3 angle). Query order and candidate
letters are shuffled with a fixed seed; file names carry no kit id. Product names go into
per-batch JSON files. The answer key is written separately and must not be shown to the model.
"""
import json
import math
import random
import string

from PIL import Image, ImageDraw, ImageFont

from common import DATA, WORK, load_published

W, H = 1456, 780          # 1.136 MP: under the ~1.15 MP limit, so the API does not downscale it
LEFT_W = 540
PAD = 10
N_BATCHES = 4
SEED = 20261203


def fit(im, w, h):
    im = im.copy()
    im.thumbnail((w, h), Image.LANCZOS)
    return im


def label(draw, xy, text, size=26, fill=(29, 78, 216)):
    font = ImageFont.load_default(size=size)
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle((bbox[0] - 5, bbox[1] - 3, bbox[2] + 5, bbox[3] + 3), fill=fill)
    draw.text((x, y), text, font=font, fill="white")


def candidates_for(kit, group_of):
    cand = [c["id"] for c in kit["af_top3"]]
    g = group_of[cand[0]]
    if g != "UNIQUE":
        cand += [k for k in sorted(group_of) if group_of[k] == g and k not in cand]
    return cand


def build_sheet(query_path, cand_ids):
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    q = fit(Image.open(query_path).convert("RGB"), LEFT_W - 2 * PAD, H - 60)
    canvas.paste(q, (PAD + (LEFT_W - 2 * PAD - q.width) // 2, 50 + (H - 60 - q.height) // 2))
    label(draw, (PAD + 6, 10), "QUERY", fill=(20, 23, 26))
    draw.line((LEFT_W, 0, LEFT_W, H), fill=(180, 180, 180), width=3)

    n = len(cand_ids)
    cols = 1 if n <= 4 else 2
    rows = math.ceil(n / cols)
    cell_w = (W - LEFT_W - PAD) // cols
    cell_h = (H - PAD) // rows
    letters = string.ascii_uppercase[:n]
    for j, (letter, kid) in enumerate(zip(letters, cand_ids)):
        r, c = divmod(j, cols)
        x0, y0 = LEFT_W + PAD + c * cell_w, PAD // 2 + r * cell_h
        draw.rectangle((x0, y0, x0 + cell_w - PAD, y0 + cell_h - 4), outline=(200, 200, 200), width=2)
        label(draw, (x0 + 8, y0 + 8), letter, size=30)
        vx0 = x0 + 46
        vw = (cell_w - PAD - 50) // 3
        for k, v in enumerate(["v1", "v2", "v3"]):
            im = fit(Image.open(DATA / f"catalog_{v}" / f"{kid}.jpg").convert("RGB"), vw - 6, cell_h - 14)
            canvas.paste(im, (vx0 + k * vw + (vw - im.width) // 2, y0 + 5 + (cell_h - 10 - im.height) // 2))
    return canvas


def main():
    pub = load_published()
    kits = pub["kits"]
    group_of = {k["id"]: k["group"] for k in kits}
    name_of = {k["id"]: k["name"] for k in kits}
    rng = random.Random(SEED)
    order = list(range(len(kits)))
    rng.shuffle(order)

    (WORK / "sheets").mkdir(parents=True, exist_ok=True)
    (WORK / "batches").mkdir(parents=True, exist_ok=True)
    key, batches = {}, [dict() for _ in range(N_BATCHES)]
    for pos, ki in enumerate(order):
        kit = kits[ki]
        qid = f"q{pos + 1:03d}"
        cand = candidates_for(kit, group_of)
        rng.shuffle(cand)
        letters = dict(zip(string.ascii_uppercase, cand))
        build_sheet(DATA / "eval_final" / f"{kit['id']}.jpg", cand).save(WORK / "sheets" / f"{qid}.png", optimize=True)
        top = kit["af_top3"]
        key[qid] = {
            "kit": kit["id"], "tier": kit["eval_tier"], "group": kit["group"],
            "letters": letters,
            "gt_letter": next((L for L, k in letters.items() if k == kit["id"]), None),
            "published_top1": top[0]["id"], "published_rank": kit["af_rank"],
            "published_margin": round(top[0]["score"] - top[1]["score"], 4),
        }
        batches[pos % N_BATCHES][qid] = {L: name_of[k] for L, k in letters.items()}
    for b, content in enumerate(batches, 1):
        (WORK / "batches" / f"batch_{b}.json").write_text(json.dumps(content, ensure_ascii=False, indent=1))
    (WORK / "answer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    n_cand = [len(v["letters"]) for v in key.values()]
    print(f"{len(key)} sheets, candidates/query mean={sum(n_cand) / len(n_cand):.2f} max={max(n_cand)}, "
          f"recall={sum(v['gt_letter'] is not None for v in key.values())}/100")


if __name__ == "__main__":
    main()
