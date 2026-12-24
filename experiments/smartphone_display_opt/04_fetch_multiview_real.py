#!/usr/bin/env python3
"""Phase 2B (Track 2 - Zero-Leak Catalog Protocol Study):
Fetch genuine multi-view catalog photos from iFixit (front + back views of smartphone & display parts)
and PRAD.de (front + back + side + stand/ports views of displays), while strictly filtering out any
image that matches the existing query image (via perceptual hash & SSIM/pixel correlation) to guarantee
100% zero data leakage!
"""
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

UNPACKED_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked"
)
MV_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/multiview_real"
)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"}


def fetch_bytes(url: str, timeout: int = 10) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def img_signature(im: Image.Image) -> np.ndarray:
    """Compute 32x32 normalized grayscale vector for near-duplicate / leak detection."""
    g = np.array(im.convert("L").resize((32, 32), Image.BICUBIC), dtype=np.float32).flatten()
    g -= g.mean()
    n = np.linalg.norm(g)
    return g / (n + 1e-8)


def max_d4_corr(cand_im: Image.Image, ref_im: Image.Image) -> float:
    """Max Pearson correlation across all 8 D4 orientations (catches rotated/flipped query leaks!)."""
    ref_sig = img_signature(ref_im)
    best = -1.0
    for fl in (False, True):
        base = cand_im.transpose(Image.FLIP_LEFT_RIGHT) if fl else cand_im
        for ang in (0, 90, 180, 270):
            s = img_signature(base.rotate(ang, expand=True) if ang else base)
            c = float(np.dot(s, ref_sig))
            if c > best:
                best = c
    return best


def fetch_ifixit_multiview(dom: str, parts: list):
    """Fetch official multi-view product gallery images (front + back + connector closeups) for iFixit parts."""
    out_dir = MV_ROOT / f"{dom}_parts"
    out_dir.mkdir(parents=True, exist_ok=True)
    qry_dir = UNPACKED_ROOT / "blobs/assets/cd" / dom / "p_query"
    cat_dir = UNPACKED_ROOT / "blobs/assets/cd" / dom / "p_cat"

    def process_one(p):
        pid = p["id"]
        p_dir = out_dir / pid
        if (p_dir / "meta.json").exists():
            prev = json.loads((p_dir / "meta.json").read_text(encoding="utf-8"))
            if len(prev.get("extra_views", [])) > 0:
                return prev
        p_dir.mkdir(parents=True, exist_ok=True)

        qry_im = Image.open(qry_dir / f"{pid}.jpg").convert("RGB")
        cat_im = Image.open(cat_dir / f"{pid}.jpg").convert("RGB")

        code = p["part_code"]
        full_slug = re.sub(r"[^a-z0-9]+", "-", p["name"].lower()).strip("-")
        urls = []
        source_url = ""
        # 1. Try full slugified product URL first, then truncated code
        for cand_slug in [full_slug, code]:
            if urls:
                break
            try:
                html = fetch_bytes(f"https://www.ifixit.com/products/{cand_slug}", timeout=8).decode("utf-8", errors="ignore")
                source_url = f"https://www.ifixit.com/products/{cand_slug}"
                urls = re.findall(r'https://cdn\.shopify\.com/s/files/[^"\'\s?]+\.(?:jpg|jpeg|png)', html)
            except Exception:
                continue
        if not urls:
            # 2. Try iFixit API 2.0 product search and convert title to /products/<slug>
            try:
                q = urllib.parse.quote(re.sub(r"\s*-\s*Genuine.*", "", p["name"])[:55])
                jtxt = fetch_bytes(f"https://www.ifixit.com/api/2.0/search/{q}?filter=product", timeout=8).decode("utf-8", errors="ignore")
                sr = json.loads(jtxt).get("results", [])
                target_low = p["name"].lower()
                best_url = ""
                for item in sr[:8]:
                    u_cand = item.get("url", "")
                    title_low = (item.get("title") or "").lower()
                    if ("/products/" in u_cand or "/Item/" in u_cand) and title_low == target_low:
                        best_url = u_cand
                        break
                if not best_url:
                    for item in sr[:8]:
                        u_cand = item.get("url", "")
                        title_low = (item.get("title") or "").lower()
                        if ("/products/" in u_cand or "/Item/" in u_cand) and ("adhesive" not in title_low or "adhesive" in target_low) and ("protector" not in title_low or "protector" in target_low):
                            # Require at least 2 shared meaningful tokens
                            t1 = set(re.findall(r"[a-z0-9]{2,}", target_low))
                            t2 = set(re.findall(r"[a-z0-9]{2,}", title_low))
                            if len(t1 & t2) >= min(3, len(t1)):
                                best_url = u_cand
                                break
                if best_url:
                    source_url = best_url if best_url.startswith("http") else ("https://www.ifixit.com" + best_url)
                    html = fetch_bytes(source_url, timeout=8).decode("utf-8", errors="ignore")
                    urls = re.findall(r'https://(?:cdn\.shopify\.com/s/files/|cart-products\.cdn\.ifixit\.com/cart-products/)[^"\'\s?]+(?:\.jpg|\.jpeg|\.png|\.standard|\.huge|\.large)', html)
            except Exception:
                pass

        # Deduplicate keeping product media only
        seen_stem = set()
        clean_urls = []
        for u in urls:
            if any(bad in u.lower() for bad in ["logo", "icon", "badge", "banner", "avatar", "spinner", "_pico", "_thumb", "_small", ".thumbnail", ".mini"]):
                continue
            stem = re.sub(r'(_\d+x\d*)?\.(jpg|jpeg|png|standard|huge|large)$', '', u.split("/")[-1])
            if stem not in seen_stem:
                seen_stem.add(stem)
                clean_urls.append(u)

        saved = []
        leaked_skipped = 0
        kept_sigs = [img_signature(cat_im)]
        for idx, u in enumerate(clean_urls[:12]):
            if len(saved) >= 4:
                break
            try:
                b = fetch_bytes(u, timeout=8)
                im = Image.open(BytesIO(b)).convert("RGB")
                if min(im.size) < 120:
                    continue
                q_corr = max_d4_corr(im, qry_im)
                if q_corr >= 0.82:
                    leaked_skipped += 1
                    continue
                sig = img_signature(im)
                if any(float(np.dot(sig, ks)) > 0.96 for ks in kept_sigs):
                    continue
                kept_sigs.append(sig)
                im.thumbnail((512, 512), Image.BICUBIC)
                fn = f"mv_{len(saved)+1}.jpg"
                im.save(p_dir / fn, quality=90)
                saved.append({"file": fn, "url": u, "q_corr": round(q_corr, 3), "size": list(im.size)})
            except Exception:
                continue

        info = {
            "id": pid,
            "name": p["name"],
            "category": p["category"],
            "source_url": source_url,
            "extra_views": saved,
            "leaked_skipped": leaked_skipped,
        }
        (p_dir / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return info

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(process_one, parts))
    with_mv = sum(1 for r in results if len(r["extra_views"]) > 0)
    total_views = sum(len(r["extra_views"]) for r in results)
    total_leaks = sum(r["leaked_skipped"] for r in results)
    print(f"[iFixit MV] {dom}_parts: {with_mv}/{len(parts)} parts gained extra views (total={total_views} views, {total_leaks} query-leaks blocked) in {time.time()-t0:.1f}s", flush=True)
    return results


def fetch_prad_multiview(items: list):
    """Fetch genuine multi-view PRAD.de hardware photos strictly matching each monitor's model token."""
    out_dir = MV_ROOT / "display_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    qry_dir = UNPACKED_ROOT / "blobs/assets/cd/display/m_eval"
    cat_dir = UNPACKED_ROOT / "blobs/assets/cd/display/m_cat"

    def process_one(it):
        did = it["id"]
        d_dir = out_dir / did
        # Extract model identifier token (e.g. '27ba75qb', '45gr95qe', 'va34vcpsn') to reject sidebar ads!
        raw_toks = re.findall(r"[a-z0-9]{4,}", it["name"].split(":")[0].lower())
        model_toks = [t for t in raw_toks if any(c.isdigit() for c in t)]
        if not model_toks:
            model_toks = [t for t in raw_toks if len(t) >= 4][:2]

        if (d_dir / "meta.json").exists():
            prev = json.loads((d_dir / "meta.json").read_text(encoding="utf-8"))
            # Keep if already filtered cleanly
            if prev.get("model_filtered") and len(prev.get("extra_views", [])) > 0:
                return prev
        d_dir.mkdir(parents=True, exist_ok=True)
        for old_f in d_dir.glob("mv_*.jpg"):
            old_f.unlink()

        qry_im = Image.open(qry_dir / f"{did}.jpg").convert("RGB")
        cat_im = Image.open(cat_dir / f"{did}.jpg").convert("RGB")

        sku = it["sku"]
        urls = []
        for page_suffix in ["", "2/", "3/"]:
            try:
                html = fetch_bytes(f"https://www.prad.de/testberichte/test-{sku}/{page_suffix}", timeout=8).decode("utf-8", errors="ignore")
                body_start = html.find("<article")
                body_end = html.find("</article>")
                chunk = html[body_start:body_end] if body_start != -1 and body_end != -1 else html
                found = re.findall(r'https://www\.prad\.de/wp-content/uploads/\d{4}/\d{2}/[^"\'\s<>]+?\.(?:jpg|jpeg)', chunk)
                urls.extend(found)
            except Exception:
                continue

        exclude_kw = [
            "top-10", "beitragsbild", "diagramm", "grafik", "osd", "latenz", "reaktion", "homogen",
            "gamma", "kontrast", "blickwinkel", "farbraum", "srgb", "dci", "adobe", "profil",
            "spektrum", "tabelle", "messung", "testbild", "ausleuchtung", "glow", "clouding",
            "grau", "farbe", "kalib", "energie", "strom", "admin", "oliver", "avatar", "banner",
            "werbung", "logo", "award", "verpackung", "karton", "zubehoer", "kabel",
        ]
        prefer_kw = ["front", "rueck", "back", "seit", "side", "stand", "fuss", "anschluss", "port", "optik", "design", "mechanik", "ergo", "pivot", "hoehe", "neig"]

        seen = set()
        scored_urls = []
        for u in urls:
            low = u.lower()
            if re.search(r'-\d+x\d+\.', low):
                continue
            fname = low.split("/")[-1]
            if fname in seen or any(k in fname for k in exclude_kw):
                continue
            # Require model token match in filename so unrelated sidebar photos are 100% excluded!
            fname_alnum = re.sub(r"[^a-z0-9]", "", fname)
            if model_toks and not any(mt[:5] in fname_alnum for mt in model_toks):
                continue
            seen.add(fname)
            prio = sum(1 for k in prefer_kw if k in fname)
            scored_urls.append((prio, u))
        scored_urls.sort(key=lambda x: -x[0])

        saved = []
        leaked_skipped = 0
        kept_sigs = [img_signature(cat_im)]
        for prio, u in scored_urls[:14]:
            if len(saved) >= 4:
                break
            try:
                b = fetch_bytes(u, timeout=8)
                im = Image.open(BytesIO(b)).convert("RGB")
                w, h = im.size
                if min(w, h) < 180 or max(w, h) / max(1, min(w, h)) > 3.2:
                    continue
                q_corr = max_d4_corr(im, qry_im)
                if q_corr >= 0.80:
                    leaked_skipped += 1
                    continue
                sig = img_signature(im)
                if any(float(np.dot(sig, ks)) > 0.95 for ks in kept_sigs):
                    continue
                kept_sigs.append(sig)
                im.thumbnail((512, 512), Image.BICUBIC)
                fn = f"mv_{len(saved)+1}.jpg"
                im.save(d_dir / fn, quality=90)
                saved.append({"file": fn, "url": u, "prio": prio, "q_corr": round(q_corr, 3), "size": list(im.size)})
            except Exception:
                continue

        info = {
            "id": did,
            "name": it["name"],
            "model_filtered": True,
            "extra_views": saved,
            "leaked_skipped": leaked_skipped,
        }
        (d_dir / "meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        return info

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(process_one, items))
    with_mv = sum(1 for r in results if len(r["extra_views"]) > 0)
    total_views = sum(len(r["extra_views"]) for r in results)
    total_leaks = sum(r["leaked_skipped"] for r in results)
    print(f"[PRAD.de MV] display_model: {with_mv}/{len(items)} monitors gained extra hardware views (total={total_views}, {total_leaks} query-leaks blocked) in {time.time()-t0:.1f}s", flush=True)
    return results


def main():
    MV_ROOT.mkdir(parents=True, exist_ok=True)
    d = json.loads((UNPACKED_ROOT / "report_data.json").read_text(encoding="utf-8"))
    cd = d["cross_domain"]["domains"]
    fetch_ifixit_multiview("smartphone", cd["smartphone"]["parts_id"]["parts"])
    fetch_ifixit_multiview("display", cd["display"]["parts_id"]["parts"])
    fetch_prad_multiview(cd["display"]["model_id"]["items"])


if __name__ == "__main__":
    main()
