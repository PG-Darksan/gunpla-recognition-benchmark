#!/usr/bin/env python3
"""
Build 3 downloadable ZIP archives for external PC GPT/Claude evaluation + encrypt each archive
with AES-256-GCM + PBKDF2-HMAC-SHA256 (same GPEN binary format & passphrase as payload.enc)
for zero-plaintext-leakage hosting on encrypted GitHub Pages.

Usage:
  REPORT_PASSWORD='...' python3 scripts/build_gpt_download_packs.py /path/to/gunpla-id-pages/downloads
"""
import io
import json
import os
import random
import secrets
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from prepare_vlm_blind_eval import compute_step7_top5_all, render_pattern_c_sheet, render_direct_100_assets
from merge_contour_bg_results import reconstruct_raw_pc_keys, bg_pixel_std

ROOT = Path("/home/antigravity/gunpla-id-benchmark")
DATA_DIR = ROOT / "data"
CONTOUR_DIR = DATA_DIR / "contour_bg"
SCRIPTS_DIR = ROOT / "scripts"
TMP_PACKS = Path("/tmp/gpt_eval_packs")
TMP_PACKS.mkdir(parents=True, exist_ok=True)

ITERATIONS = 600_000

README_GPT = """# ガンプラ 100×100（＋未知20件）GPT / Claude / Gemini 検証キット

本キットは、検証レポート（`https://pg-darksan.github.io/gunpla-recognition-report/`）と**完全に同一の条件・同一のブラインドシート**を使って、別PCから OpenAI GPT（`gpt-4.1` / `gpt-4o` / `o4-mini`）・Anthropic Claude（`claude-sonnet-4`）・Google Gemini を実測評価するためのデータ＆スクリプト一式です。

## パック構成
1. **Pack 1 (`gunpla_pattern_c_sheets_ready.zip`)** — すぐGPT検証を実行できる即戦力セット
   - `sheets_raw_bg/` : 生画像＋背景そのまま（120枚：登録済100＋未知20）
   - `sheets_contour_line/` : 赤輪郭線＋背景そのまま（120枚）
   - `sheets_contour_dim_bg/` : 赤輪郭線＋背景減光ボカシ（120枚）
   - `direct_100/` : カタログ100製品 5×5 一覧シート（4枚）
   - `meta/pattern_c_keys.json` : シャッフル対応表・正解ラベル・Step 7マージン・背景複雑度フラグ
   - `meta/dataset_meta.json` : 全100カタログ＋20未知キットの詳細メタ情報
   - `run_gpt_eval.py` : 追加pip不要（Python 3.9+ 標準ライブラリのみ）の自動評価＆採点スクリプト
2. **Pack 2 (`gunpla_base_images_and_masks.zip`)** — 元画像・マスク一式
   - `images/catalog_v1/` (正面100), `catalog_v2/` (背面100), `catalog_v3/` (斜め100)
   - `images/eval_raw/` (評価100), `images/unknown_raw/` (未知20)
   - `images/masks_eval/`, `images/masks_unknown/` (被写体マスクPNG 120枚)
3. **Pack 3 (`gunpla_preprocessed_contour_crop.zip`)** — 前処理済み画像一式（全640枚）
   - `images/eval_crop/`, `unknown_crop/` (被写体BBoxクロップ)
   - `images/eval_contour_line/`, `unknown_contour_line/` (赤輪郭線＋背景)
   - `images/eval_contour_dim_bg/`, `unknown_contour_dim_bg/` (赤輪郭線＋背景減光ボカシ)
   - `images/eval_bbox_overlay/`, `eval_dim_bg_noline/`, `eval_optical_halo/`

## クイックスタート（OpenAI GPT-4.1 で検証する場合）

Python 3.9 以降があれば `pip install` 不要でそのまま実行できます。

### macOS / Linux
```bash
unzip gunpla_pattern_c_sheets_ready.zip -d gunpla_gpt_eval
cd gunpla_gpt_eval

# まず10枚だけ疎通テスト（約10秒）
OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant raw_bg --limit 10

# ① 生画像＋背景そのまま 全120枚（約1〜2分・API費目安 約20〜40円）
OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant raw_bg

# ② 赤輪郭線＋背景そのまま 全120枚
OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant contour_line

# ③ 赤輪郭線＋背景減光ボカシ 全120枚
OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant contour_dim_bg
```

### Windows (PowerShell)
```powershell
Expand-Archive gunpla_pattern_c_sheets_ready.zip -DestinationPath gunpla_gpt_eval
cd gunpla_gpt_eval
$env:OPENAI_API_KEY="sk-..."
python run_gpt_eval.py --provider openai --model gpt-4.1 --variant raw_bg
python run_gpt_eval.py --provider openai --model gpt-4.1 --variant contour_line
```

### Claude / Gemini で実行する場合
```bash
ANTHROPIC_API_KEY="sk-ant-..." python3 run_gpt_eval.py --provider anthropic --model claude-sonnet-4-20250514 --variant raw_bg
GEMINI_API_KEY="AIza..." python3 run_gpt_eval.py --provider gemini --model gemini-2.5-flash --variant contour_line
```

## 出力される評価指標
実行完了時に自動で以下がコンソール＆ `results/*.json` に出力されます：
- **Always-On Top-1**（全件 VLM 判定、T1/T2/T3/T4 ティア別、近似57件クラスタ精度、同MS別グレード誤認数）
- **Hybrid-45% Top-1**（Step 7 ベクトル検索が僅差の45%のみ VLM 発動した場合の最終精度）
- **Open-Set AUROC**（カタログ外・未知20件の検知精度：全体 / 独立未知 / 近似別グレード未知、未知棄却数 / 20）
- **応答時間（秒/件）・実測入力/出力トークン数・1,000件あたり概算費用（円）**

*(※途中中断しても、同じコマンドを再実行すれば完了済みのQ番号を自動スキップして再開します)*
"""


def encrypt_bytes(plaintext: bytes, password: str) -> bytes:
    salt = secrets.token_bytes(16)
    iv = secrets.token_bytes(12)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITERATIONS)
    key = kdf.derive(password.encode("utf-8"))
    ct = AESGCM(key).encrypt(iv, plaintext, None)
    return b"GPEN" + struct.pack(">I", ITERATIONS) + salt + iv + ct


def reencode_jpeg_bytes(img_path: Path, quality: int = 80) -> bytes:
    im = Image.open(img_path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def ensure_raw_sheets_and_unified_keys() -> tuple[Path, Path, dict]:
    """Ensure raw_bg Pattern C sheets + Direct-100 catalog sheets exist and build unified pattern_c_keys.json."""
    raw_dir = Path("/tmp/gpt_sheets_raw_bg")
    direct_dir = Path("/tmp/vlm_blind/direct_100")
    cat_meta, unk_meta, sim_k_rr, sim_u_rr, sim_k_base, sim_u_base = compute_step7_top5_all()

    raw_keys = reconstruct_raw_pc_keys()
    raw_dir.mkdir(parents=True, exist_ok=True)
    if len(list(raw_dir.glob("Q*.jpg"))) < 120:
        print("Rendering 120 raw_bg Pattern C sheets...", flush=True)
        for q_code, k in sorted(raw_keys.items()):
            img_path = DATA_DIR / ("eval_final" if k["kind"] == "known" else "unknown_final") / f"{k['true_id']}.jpg"
            cands = [k["letter_map"][L] for L in ["A", "B", "C", "D", "E"]]
            render_pattern_c_sheet(img_path, cands, raw_dir / f"{q_code}.jpg", q_code)

    if not (direct_dir / "CAT_4.jpg").exists():
        print("Rendering 4 Direct-100 catalog gallery sheets...", flush=True)
        direct_dir.mkdir(parents=True, exist_ok=True)
        render_direct_100_assets(cat_meta, random.Random(20261202))

    contour_keys = json.loads(Path("/tmp/vlm_contour_keys/keys.json").read_text())

    # Attach zero-leakage bg_cluttered flag (bg_std > 30) to all 3 key maps
    clutter_map = {
        k["true_id"]: (bg_pixel_std(k["kind"], k["true_id"]) > 30.0)
        for k in raw_keys.values()
    }
    for kmap in (raw_keys, contour_keys["contour_line"], contour_keys["contour_dim_bg"]):
        for k in kmap.values():
            k["bg_cluttered"] = clutter_map[k["true_id"]]

    unified_keys = {
        "raw_bg": raw_keys,
        "contour_line": contour_keys["contour_line"],
        "contour_dim_bg": contour_keys["contour_dim_bg"],
    }
    return raw_dir, direct_dir, unified_keys


def add_dir_to_zip(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str, pattern: str = "*", reencode_q: int | None = None):
    for p in sorted(src_dir.glob(pattern)):
        if not p.is_file():
            continue
        arc = f"{arc_prefix}/{p.name}"
        if reencode_q is not None and p.suffix.lower() in (".jpg", ".jpeg"):
            zf.writestr(arc, reencode_jpeg_bytes(p, quality=reencode_q), compress_type=zipfile.ZIP_STORED)
        else:
            ctype = zipfile.ZIP_STORED if p.suffix.lower() in (".jpg", ".jpeg", ".png") else zipfile.ZIP_DEFLATED
            zf.write(p, arc, compress_type=ctype)


def build_packs(enc_out_dir: Path, password: str):
    enc_out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir, direct_dir, unified_keys = ensure_raw_sheets_and_unified_keys()

    keys_bytes = json.dumps(unified_keys, ensure_ascii=False, indent=2).encode("utf-8")
    meta_bytes = (DATA_DIR / "dataset_meta.json").read_bytes()
    script_bytes = (SCRIPTS_DIR / "run_gpt_eval.py").read_bytes()
    readme_bytes = README_GPT.encode("utf-8")

    # --- Pack 1: Ready-to-run Pattern C Sheets (3 variants x 120) + Direct-100 Catalog Sheets + Scripts ---
    p1_zip = TMP_PACKS / "gunpla_pattern_c_sheets_ready.zip"
    with zipfile.ZipFile(p1_zip, "w") as zf:
        zf.writestr("README_GPT_EVAL.md", readme_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("run_gpt_eval.py", script_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta/dataset_meta.json", meta_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta/pattern_c_keys.json", keys_bytes, compress_type=zipfile.ZIP_DEFLATED)
        # Quality 70 keeps 1580x580 Gunpla sheets crisp while keeping Pack 1 cleanly under GitHub's 50 MB limit!
        add_dir_to_zip(zf, raw_dir, "sheets_raw_bg", "Q*.jpg", reencode_q=70)
        add_dir_to_zip(zf, Path("/tmp/vlm_contour_blind/contour_line"), "sheets_contour_line", "Q*.jpg", reencode_q=70)
        add_dir_to_zip(zf, Path("/tmp/vlm_contour_blind/contour_dim_bg"), "sheets_contour_dim_bg", "Q*.jpg", reencode_q=70)
        add_dir_to_zip(zf, direct_dir, "direct_100", "CAT_*.jpg", reencode_q=74)

    # --- Pack 2: Base Original Images (Catalog 3-View 300 + Eval 100 + Unknown 20 + Masks 120) ---
    p2_zip = TMP_PACKS / "gunpla_base_images_and_masks.zip"
    with zipfile.ZipFile(p2_zip, "w") as zf:
        zf.writestr("README_GPT_EVAL.md", readme_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("run_gpt_eval.py", script_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta/dataset_meta.json", meta_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta/pattern_c_keys.json", keys_bytes, compress_type=zipfile.ZIP_DEFLATED)
        add_dir_to_zip(zf, DATA_DIR / "catalog_v1", "images/catalog_v1", "*.jpg")
        add_dir_to_zip(zf, DATA_DIR / "catalog_v2", "images/catalog_v2", "*.jpg")
        add_dir_to_zip(zf, DATA_DIR / "catalog_v3", "images/catalog_v3", "*.jpg")
        add_dir_to_zip(zf, DATA_DIR / "eval_final", "images/eval_raw", "*.jpg")
        add_dir_to_zip(zf, DATA_DIR / "unknown_final", "images/unknown_raw", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "masks_eval", "images/masks_eval", "*.png")
        add_dir_to_zip(zf, CONTOUR_DIR / "masks_unknown", "images/masks_unknown", "*.png")

    # --- Pack 3: Preprocessed Images (BBox Crop + All 5 Contour+BG Variants) ---
    p3_zip = TMP_PACKS / "gunpla_preprocessed_contour_crop.zip"
    with zipfile.ZipFile(p3_zip, "w") as zf:
        zf.writestr("README_GPT_EVAL.md", readme_bytes, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("meta/dataset_meta.json", meta_bytes, compress_type=zipfile.ZIP_DEFLATED)
        add_dir_to_zip(zf, DATA_DIR / "crop_eval", "images/eval_crop", "*.jpg")
        add_dir_to_zip(zf, DATA_DIR / "crop_unknown", "images/unknown_crop", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "eval_contour_line", "images/eval_contour_line", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "unknown_contour_line", "images/unknown_contour_line", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "eval_contour_dim_bg", "images/eval_contour_dim_bg", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "unknown_contour_dim_bg", "images/unknown_contour_dim_bg", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "eval_bbox_overlay", "images/eval_bbox_overlay", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "eval_dim_bg_noline", "images/eval_dim_bg_noline", "*.jpg")
        add_dir_to_zip(zf, CONTOUR_DIR / "eval_optical_halo", "images/eval_optical_halo", "*.jpg")

    manifest = []
    for zip_path, enc_name, label in [
        (p1_zip, "pack_sheets.zip.enc", "Pack 1: GPT即戦力ブラインドシート3種×120枚＋スクリプト"),
        (p2_zip, "pack_base.zip.enc", "Pack 2: 元画像一式（カタログ3面300枚＋評価100＋未知20＋マスク）"),
        (p3_zip, "pack_preproc.zip.enc", "Pack 3: 前処理済み画像一式（BBoxクロップ＋輪郭強調5種 全640枚）"),
    ]:
        raw_bytes = zip_path.read_bytes()
        enc_bytes = encrypt_bytes(raw_bytes, password)
        (enc_out_dir / enc_name).write_bytes(enc_bytes)
        mb = len(enc_bytes) / (1024 * 1024)
        print(f"  Built {zip_path.name:40s} -> {enc_name:22s} ({mb:.2f} MB)", flush=True)
        manifest.append({"file": enc_name, "zip_name": zip_path.name, "size_mb": round(mb, 1), "label": label})

    (TMP_PACKS / "packs_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("All 3 encrypted download packs built cleanly!")


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: REPORT_PASSWORD='...' python3 scripts/build_gpt_download_packs.py <enc_out_dir>")
    pw = os.environ.get("REPORT_PASSWORD", "").strip()
    if len(pw) < 8:
        raise SystemExit("REPORT_PASSWORD env var must be >= 8 chars.")
    build_packs(Path(sys.argv[1]), pw)


if __name__ == "__main__":
    main()
