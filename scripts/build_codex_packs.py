#!/usr/bin/env python3
"""
Build two Codex-ready downloadable ZIP packs (and optionally AES-256-GCM encrypt them
into <enc_out_dir>/downloads/ using the exact GPEN binary format shared with payload.enc):

  1. Pack A (`gunpla_codex_report_and_assets.zip` -> `pack_codex_report_bundle.zip.enc`):
     - Complete GitHub Pages report text & code (`docs/index.html`, `style.css`, `app.js`, `data/benchmark_data.json`)
     - All 552 report image assets (`docs/assets/**`)
     - `README.md`, `CODEX_EVAL_GUIDE.md`
     - All 9-model raw blind answers & summary (`experiments/multimodel_vlm/**`) + Claude 13-config results
     - Reproducible scripts (`scripts/**`)

  2. Pack B (`gunpla_codex_multimodel_sheets.zip` -> `pack_codex_multimodel_sheets.zip.enc`):
     - Exact same 120 Model-ID 3-view contact sheets + 100 Parts-ID full-res runner sheets
       generated with identical deterministic seeds (20261206 / 20261207) as the 9-model benchmark
     - Separated `blind_input/` (zero answers) and `secret_keys/` (grading only)
     - Standalone `score_codex_results.py` and `CODEX_EVAL_GUIDE.md`

Usage:
  # Build & verify plaintext ZIPs in /tmp/codex_packs only:
  python3 scripts/build_codex_packs.py --plain-only

  # Build AND encrypt into gunpla-recognition-report/downloads/:
  REPORT_PASSWORD='...' python3 scripts/build_codex_packs.py /path/to/gunpla-recognition-report/downloads
"""
import argparse
import io
import json
import math
import os
import random
import secrets
import string
import struct
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
ASSETS = DOCS_DIR / "assets"
SCRIPTS = REPO_ROOT / "scripts"
BENCH_JSON = DOCS_DIR / "data" / "benchmark_data.json"
CACHE_DIR = Path("/tmp/gunpla_dalong_cache")
TMP_OUT = Path("/tmp/codex_packs")
ITERATIONS = 600_000

# Import deterministic helpers directly from prepare_multimodel_eval.py
sys.path.insert(0, str(SCRIPTS))
import prepare_multimodel_eval as pme  # noqa: E402


def encrypt_bytes(plaintext: bytes, password: str) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    salt = secrets.token_bytes(16)
    iv = secrets.token_bytes(12)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITERATIONS)
    key = kdf.derive(password.encode("utf-8"))
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    return b"GPEN" + struct.pack(">I", ITERATIONS) + salt + iv + ct


def reencode_jpg(path: Path, quality: int = 82) -> bytes:
    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def ensure_multimodel_sheets(work_dir: Path) -> tuple[Path, Path]:
    """Generate identical deterministic Suite A (120) & Suite B (100) blind sheets into work_dir."""
    pub_dir = work_dir / "blind_input"
    key_dir = work_dir / "secret_keys"
    if (
        (key_dir / "model_id_keys.json").exists()
        and (key_dir / "parts_id_keys.json").exists()
        and len(list((pub_dir / "model_id" / "sheets").glob("M*.jpg"))) == 120
        and len(list((pub_dir / "parts_id" / "sheets").glob("P*.jpg"))) == 100
    ):
        print(f"[Sheets] Reusing already-built sheets in {work_dir}", flush=True)
        return pub_dir, key_dir

    # Point prepare_multimodel_eval output dirs to our clean work_dir
    pme.PUB_DIR = pub_dir
    pme.KEY_DIR = key_dir
    pme.CACHE_DIR = CACHE_DIR

    manifest = json.loads((SCRIPTS / "dataset_manifest_raw.json").read_text(encoding="utf-8"))
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    pme.download_dalong_assets(manifest)
    pme.build_model_id_suite(bench)
    pme.build_parts_id_suite(bench)

    # Rewrite batch JSON `sheet` paths to relative paths so Pack B works on any OS/PC!
    for suite in ("model_id", "parts_id"):
        for b in range(1, 5):
            bp = pub_dir / suite / f"batch_{b}.json"
            items = json.loads(bp.read_text(encoding="utf-8"))
            for it in items:
                fname = Path(it["sheet"]).name
                it["sheet"] = f"blind_input/{suite}/sheets/{fname}"
            bp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    return pub_dir, key_dir


def add_tree(zf: zipfile.ZipFile, src_dir: Path, arc_root: str, skip_suffixes: tuple[str, ...] = (".pyc",)) -> int:
    cnt = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix.lower() in skip_suffixes:
            continue
        rel = p.relative_to(src_dir).as_posix()
        arc = f"{arc_root}/{rel}" if arc_root else rel
        ctype = zipfile.ZIP_STORED if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else zipfile.ZIP_DEFLATED
        zf.write(p, arc, compress_type=ctype)
        cnt += 1
    return cnt


def build_pack_a(out_zip: Path) -> dict:
    """Pack A: Report source text/HTML/JS/JSON + all 552 docs/assets images + raw 9-model & Claude results + scripts."""
    n_files = 0
    with zipfile.ZipFile(out_zip, "w") as zf:
        for fname in ("README.md", "CODEX_EVAL_GUIDE.md", "CLOUDFLARE_ACCESS_SETUP.md"):
            fp = REPO_ROOT / fname
            if fp.exists():
                zf.write(fp, fname, compress_type=zipfile.ZIP_DEFLATED)
                n_files += 1
        n_files += add_tree(zf, DOCS_DIR, "docs")
        n_files += add_tree(zf, REPO_ROOT / "experiments" / "multimodel_vlm", "experiments/multimodel_vlm")
        cr_res = REPO_ROOT / "experiments" / "claude_rerank" / "results"
        if cr_res.exists():
            n_files += add_tree(zf, cr_res, "experiments/claude_rerank/results")
            cr_rm = REPO_ROOT / "experiments" / "claude_rerank" / "README.md"
            if cr_rm.exists():
                zf.write(cr_rm, "experiments/claude_rerank/README.md", compress_type=zipfile.ZIP_DEFLATED)
                n_files += 1
        n_files += add_tree(zf, SCRIPTS, "scripts")

    mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Pack A] {out_zip.name}: {n_files} files, {mb:.2f} MB", flush=True)
    return {"zip": out_zip.name, "files": n_files, "size_mb": round(mb, 2)}


def build_pack_b(out_zip: Path, pub_dir: Path, key_dir: Path, jpg_quality: int = 80) -> dict:
    """Pack B: Exact 9-model blind contact sheets (120 Model-ID + 100 Parts-ID) + separated secret_keys + scorer."""
    n_files = 0
    with zipfile.ZipFile(out_zip, "w") as zf:
        for src, arc in [
            (REPO_ROOT / "CODEX_EVAL_GUIDE.md", "CODEX_EVAL_GUIDE.md"),
            (SCRIPTS / "score_codex_results.py", "score_codex_results.py"),
        ]:
            zf.write(src, arc, compress_type=zipfile.ZIP_DEFLATED)
            n_files += 1

        # Add blind_input (re-encode sheet JPEGs cleanly at quality=80 to keep ZIP crisp and well under GitHub 50MB limit)
        for p in sorted(pub_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(pub_dir).as_posix()
            arc = f"blind_input/{rel}"
            if p.suffix.lower() in (".jpg", ".jpeg"):
                zf.writestr(arc, reencode_jpg(p, quality=jpg_quality), compress_type=zipfile.ZIP_STORED)
            else:
                zf.write(p, arc, compress_type=zipfile.ZIP_DEFLATED)
            n_files += 1

        # Add secret_keys in clearly separated folder
        for p in sorted(key_dir.glob("*.json")):
            zf.write(p, f"secret_keys/{p.name}", compress_type=zipfile.ZIP_DEFLATED)
            n_files += 1

    mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Pack B] {out_zip.name}: {n_files} files, {mb:.2f} MB", flush=True)
    return {"zip": out_zip.name, "files": n_files, "size_mb": round(mb, 2)}


def build_pack_c(out_zip: Path) -> dict:
    """Pack C: Full high-res 3-view catalog (300) + eval (100) + unknown (20) + parts (260) raw images."""
    n_files = 0
    with zipfile.ZipFile(out_zip, "w") as zf:
        zf.write(REPO_ROOT / "CODEX_EVAL_GUIDE.md", "CODEX_EVAL_GUIDE.md", compress_type=zipfile.ZIP_DEFLATED)
        n_files += 1
        # High-res 3-view Model-ID catalog (300 images)
        for v in ("v1", "v2", "v3"):
            vdir = CACHE_DIR / f"catalog_{v}"
            if vdir.exists():
                n_files += add_tree(zf, vdir, f"model_id/catalog_{v}")
        # Model-ID eval (T1/T2 high-res when available, T3/T4 composited) + unknown (20)
        for p in sorted((ASSETS / "eval").glob("*.jpg")):
            hi = CACHE_DIR / "eval_hi" / p.name
            src = hi if hi.exists() else p
            zf.write(src, f"model_id/eval/{p.name}", compress_type=zipfile.ZIP_STORED)
            n_files += 1
        for p in sorted((ASSETS / "unknown").glob("*.jpg")):
            hi = CACHE_DIR / "unk_hi" / p.name
            src = hi if hi.exists() else p
            zf.write(src, f"model_id/unknown/{p.name}", compress_type=zipfile.ZIP_STORED)
            n_files += 1
        # Parts-ID all 3 sources + unknown (runner 80 + query 80 + manual 80 + unknown 20 = 260)
        for sub in ("runner", "query", "manual", "unknown"):
            sdir = ASSETS / "parts" / sub
            if sdir.exists():
                n_files += add_tree(zf, sdir, f"parts_id/{sub}")

    mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Pack C] {out_zip.name}: {n_files} files, {mb:.2f} MB", flush=True)
    return {"zip": out_zip.name, "files": n_files, "size_mb": round(mb, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("enc_out_dir", nargs="?", type=Path, help="Output directory for *.zip.enc files")
    ap.add_argument("--plain-only", action="store_true", help="Build plaintext ZIPs in /tmp/codex_packs without encrypting")
    args = ap.parse_args()

    TMP_OUT.mkdir(parents=True, exist_ok=True)
    sheets_work = TMP_OUT / "sheets_work"
    pub_dir, key_dir = ensure_multimodel_sheets(sheets_work)

    pack_a_zip = TMP_OUT / "gunpla_codex_report_and_assets.zip"
    pack_b_zip = TMP_OUT / "gunpla_codex_multimodel_sheets.zip"
    pack_c_zip = TMP_OUT / "gunpla_codex_raw_3view_images.zip"

    build_pack_a(pack_a_zip)
    build_pack_b(pack_b_zip, pub_dir, key_dir, jpg_quality=80)
    build_pack_c(pack_c_zip)

    if args.plain_only:
        print("Built plaintext Codex packs cleanly in", TMP_OUT)
        return

    if not args.enc_out_dir:
        raise SystemExit("Specify <enc_out_dir> or pass --plain-only")
    pw = os.environ.get("REPORT_PASSWORD", "").strip()
    if len(pw) < 8:
        raise SystemExit("REPORT_PASSWORD env var must be >= 8 chars.")

    args.enc_out_dir.mkdir(parents=True, exist_ok=True)
    for zpath, enc_name in [
        (pack_a_zip, "pack_codex_report_bundle.zip.enc"),
        (pack_b_zip, "pack_codex_multimodel_sheets.zip.enc"),
        (pack_c_zip, "pack_codex_raw_3view_images.zip.enc"),
    ]:
        enc_bytes = encrypt_bytes(zpath.read_bytes(), pw)
        dst = args.enc_out_dir / enc_name
        dst.write_bytes(enc_bytes)
        print(f"  Encrypted -> {dst} ({len(enc_bytes)/(1024*1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
