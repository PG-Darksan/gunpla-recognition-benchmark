#!/usr/bin/env python3
"""
Build a single self-contained standalone HTML file containing the entire unified report
(HTML, CSS, JS, benchmark_data.json, and all JPEG/PNG assets as base64 data URIs).
Opens directly in any browser via file:// with zero local server or network required.

Usage:
  python3 scripts/build_standalone_html.py [output_html_path]
"""
import base64
import json
import mimetypes
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
DEFAULT_OUT = ROOT / "dist" / "gunpla-recognition-unified-report.html"


def safe_inline_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def build_standalone(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    index_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (DOCS_DIR / "style.css").read_text(encoding="utf-8")
    js_text = (DOCS_DIR / "app.js").read_text(encoding="utf-8").replace("</script>", "<\\/script>")
    data_obj = json.loads((DOCS_DIR / "data" / "benchmark_data.json").read_text(encoding="utf-8"))
    favicon_b64 = base64.b64encode((DOCS_DIR / "favicon.svg").read_bytes()).decode("ascii")

    assets_root = DOCS_DIR / "assets"
    asset_map = {}
    for p in sorted(assets_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(DOCS_DIR).as_posix()
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        asset_map[rel] = f"data:{mime};base64,{b64}"

    html = index_html
    html = html.replace(
        '<link rel="icon" type="image/svg+xml" href="favicon.svg">',
        f'<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,{favicon_b64}">',
    )
    html = html.replace(
        '<link rel="stylesheet" href="style.css">',
        f"<style>\n{css_text}\n</style>",
    )
    html = html.replace('src="assets/', 'data-enc-src="assets/')

    bootstrap = (
        "<script>\n"
        f"window.__ASSET_MAP__ = {safe_inline_json(asset_map)};\n"
        f"window.__PRELOADED_DATA__ = {safe_inline_json(data_obj)};\n"
        "document.querySelectorAll('img[data-enc-src]').forEach(function(img){\n"
        "  var k = img.getAttribute('data-enc-src');\n"
        "  if (window.__ASSET_MAP__[k]) img.src = window.__ASSET_MAP__[k];\n"
        "  img.removeAttribute('data-enc-src');\n"
        "});\n"
        "</script>\n"
        f"<script>\n{js_text}\n</script>"
    )
    html = re.sub(r'<script\s+src="app\.js"\s*></script>', lambda _: bootstrap, html, count=1)

    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Standalone unified HTML built: {out_path}\n"
        f"  - Embedded {len(asset_map)} assets + CSS + JS + benchmark_data.json\n"
        f"  - File size: {size_mb:.2f} MB"
    )


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    build_standalone(out_path)


if __name__ == "__main__":
    main()
