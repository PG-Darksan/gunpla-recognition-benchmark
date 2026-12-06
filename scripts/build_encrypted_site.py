#!/usr/bin/env python3
"""
Build an end-to-end AES-256-GCM encrypted static site bundle for public GitHub Pages.
Encrypts HTML, CSS, JS, benchmark_data.json, AND all 241 JPEG assets into a single
binary ciphertext (payload.enc) using PBKDF2-HMAC-SHA256 (600,000 iterations).
Zero plaintext report content, metrics, or images exist in the output directory.

Usage:
  REPORT_PASSWORD='your-strong-password' python3 scripts/build_encrypted_site.py /path/to/output_dir
"""
import json
import mimetypes
import os
import re
import secrets
import struct
import sys
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
ITERATIONS = 600_000


LOCK_HTML = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>閲覧認証 — 技術検証レポート</title>
  <meta name="robots" content="noindex, nofollow">
  <link rel="icon" type="image/svg+xml" href="favicon.svg">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=Noto+Sans+JP:wght@400;500;700;800&display=swap" rel="stylesheet">
  <style id="lock-style">
    :root {
      --bg: #faf9f6;
      --surface: #ffffff;
      --surface-alt: #f3f1ec;
      --ink: #14171a;
      --ink-secondary: #374151;
      --ink-muted: #5b6673;
      --border: #e2dfd7;
      --cobalt: #1d4ed8;
      --cobalt-dark: #1e40af;
      --vermilion: #c81e1e;
      --vermilion-soft: #fef2f2;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: 'IBM Plex Sans', 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }
    .lock-card {
      width: 100%;
      max-width: 440px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 32px 28px;
      box-shadow: 0 8px 28px rgba(20, 23, 26, 0.06);
    }
    .lock-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-family: 'IBM Plex Mono', monospace;
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: var(--cobalt);
      text-transform: uppercase;
      margin-bottom: 12px;
    }
    .lock-card h1 {
      margin: 0 0 8px;
      font-size: 1.32rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      line-height: 1.35;
    }
    .lock-card p {
      margin: 0 0 22px;
      font-size: 0.86rem;
      color: var(--ink-secondary);
      line-height: 1.65;
    }
    .field-label {
      display: block;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--ink-secondary);
      margin-bottom: 6px;
    }
    .pw-row {
      display: flex;
      gap: 8px;
      margin-bottom: 14px;
    }
    .pw-row input {
      flex: 1;
      min-width: 0;
      padding: 10px 12px;
      font-size: 0.95rem;
      font-family: 'IBM Plex Mono', monospace;
      border: 1px solid #cdc9be;
      border-radius: 6px;
      background: var(--bg);
      color: var(--ink);
      outline: none;
    }
    .pw-row input:focus {
      border-color: var(--cobalt);
      background: #fff;
      box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12);
    }
    .toggle-btn {
      padding: 0 12px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--ink-secondary);
      border-radius: 6px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .toggle-btn:hover { background: #e8e4db; }
    .remember-row {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.8rem;
      color: var(--ink-muted);
      margin-bottom: 18px;
      cursor: pointer;
      user-select: none;
    }
    .unlock-btn {
      width: 100%;
      padding: 11px 16px;
      background: var(--cobalt);
      color: #fff;
      border: none;
      border-radius: 6px;
      font-size: 0.92rem;
      font-weight: 700;
      cursor: pointer;
      transition: background 0.15s ease;
    }
    .unlock-btn:hover:not(:disabled) { background: var(--cobalt-dark); }
    .unlock-btn:disabled { opacity: 0.65; cursor: wait; }
    .status-msg {
      margin-top: 14px;
      font-size: 0.82rem;
      min-height: 1.3em;
      color: var(--ink-muted);
    }
    .status-msg.err {
      background: var(--vermilion-soft);
      color: var(--vermilion);
      border-left: 3px solid var(--vermilion);
      padding: 9px 12px;
      border-radius: 0 4px 4px 0;
    }
    .crypto-foot {
      margin-top: 22px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      font-size: 0.74rem;
      color: var(--ink-muted);
      line-height: 1.55;
    }
  </style>
</head>
<body>
  <div class="lock-card" id="lock-card">
    <div class="lock-badge">AES-256-GCM · PROTECTED REPORT</div>
    <h1>技術検証レポート 閲覧認証</h1>
    <p>この資料（本文・データ・検証画像すべて）は AES-256-GCM で暗号化されています。共有された閲覧パスワードを入力してブラウザ内で復号してください。</p>
    <form id="unlock-form" autocomplete="off">
      <label class="field-label" for="pw-input">共通パスワード</label>
      <div class="pw-row">
        <input id="pw-input" type="password" placeholder="パスワードを入力" required autofocus>
        <button type="button" class="toggle-btn" id="toggle-pw">表示</button>
      </div>
      <label class="remember-row">
        <input type="checkbox" id="keep-session" checked>
        <span>このタブを閉じるまでロック解除を維持する</span>
      </label>
      <button type="submit" class="unlock-btn" id="unlock-btn">復号して閲覧する</button>
      <div class="status-msg" id="status-msg" role="status" aria-live="polite"></div>
    </form>
    <div class="crypto-foot">
      復号処理はお使いのブラウザ内（Web Crypto API / PBKDF2-SHA256）で完結し、パスワードが外部サーバーへ送信されることはありません。
    </div>
  </div>

  <script>
  (function () {
    const SESSION_KEY = "gp_report_pw_v1";
    const form = document.getElementById("unlock-form");
    const pwInput = document.getElementById("pw-input");
    const toggleBtn = document.getElementById("toggle-pw");
    const keepChk = document.getElementById("keep-session");
    const unlockBtn = document.getElementById("unlock-btn");
    const statusEl = document.getElementById("status-msg");
    let cachedEncBuf = null;

    toggleBtn.addEventListener("click", () => {
      const hidden = pwInput.type === "password";
      pwInput.type = hidden ? "text" : "password";
      toggleBtn.textContent = hidden ? "隠す" : "表示";
    });

    function setStatus(msg, isErr) {
      statusEl.textContent = msg;
      statusEl.className = isErr ? "status-msg err" : "status-msg";
    }

    async function decryptAndMount(password) {
      if (!window.crypto || !window.crypto.subtle) {
        throw new Error("HTTPS 環境のモダンブラウザで開いてください（Web Crypto API が利用できません）。");
      }
      unlockBtn.disabled = true;
      try {
        if (!cachedEncBuf) {
          setStatus("暗号化データを取得中...", false);
          const res = await fetch("./payload.enc", { cache: "no-cache" });
          if (!res.ok) throw new Error(`暗号化データの取得に失敗しました (HTTP ${res.status})`);
          cachedEncBuf = await res.arrayBuffer();
        }

        const view = new DataView(cachedEncBuf);
        const raw = new Uint8Array(cachedEncBuf);
        const magic = String.fromCharCode(raw[0], raw[1], raw[2], raw[3]);
        if (magic !== "GPEN") throw new Error("暗号化フォーマットが不正です。");

        const iterations = view.getUint32(4, false);
        const salt = raw.subarray(8, 24);
        const iv = raw.subarray(24, 36);
        const ciphertext = raw.subarray(36);

        setStatus("鍵を導出して復号中...", false);
        const enc = new TextEncoder();
        const keyMaterial = await crypto.subtle.importKey(
          "raw",
          enc.encode(password),
          "PBKDF2",
          false,
          ["deriveKey"]
        );
        const aesKey = await crypto.subtle.deriveKey(
          { name: "PBKDF2", salt, iterations, hash: "SHA-256" },
          keyMaterial,
          { name: "AES-GCM", length: 256 },
          false,
          ["decrypt"]
        );

        let plainBuf;
        try {
          plainBuf = await crypto.subtle.decrypt({ name: "AES-GCM", iv }, aesKey, ciphertext);
        } catch (_) {
          throw new Error("WRONG_PASSWORD");
        }

        setStatus("画像とレポートを展開中...", false);
        const pView = new DataView(plainBuf);
        const pBytes = new Uint8Array(plainBuf);
        const headerLen = pView.getUint32(0, false);
        const headerJson = new TextDecoder().decode(pBytes.subarray(4, 4 + headerLen));
        const manifest = JSON.parse(headerJson);
        const blobBase = 4 + headerLen;

        // Build zero-copy Blob URL map for all encrypted images
        const assetMap = {};
        for (const f of manifest.files) {
          const slice = pBytes.subarray(blobBase + f.offset, blobBase + f.offset + f.size);
          assetMap[f.path] = URL.createObjectURL(new Blob([slice], { type: f.mime }));
        }

        if (keepChk.checked) {
          try { sessionStorage.setItem(SESSION_KEY, password); } catch (_) {}
        } else {
          try { sessionStorage.removeItem(SESSION_KEY); } catch (_) {}
        }

        window.__ASSET_MAP__ = assetMap;
        window.__PRELOADED_DATA__ = manifest.data;

        // Expose secure browser-side decrypt-and-download helper backed by non-extractable PBKDF2 keyMaterial
        window.__DOWNLOAD_ENCRYPTED_FILE__ = async function(encUrl, saveFilename, onProgress) {
          if (onProgress) onProgress("暗号化アーカイブを取得中...");
          const res = await fetch(encUrl, { cache: "no-cache" });
          if (!res.ok) throw new Error(`取得失敗 (HTTP ${res.status})`);
          const total = Number(res.headers.get("content-length") || 0);
          let buf;
          if (res.body && res.body.getReader) {
            const reader = res.body.getReader();
            const chunks = [];
            let received = 0;
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              chunks.push(value);
              received += value.byteLength;
              if (onProgress) {
                const mb = (received / 1048576).toFixed(1);
                const totStr = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MB` : " MB";
                onProgress(`ダウンロード中 ${mb}${totStr}...`);
              }
            }
            const merged = new Uint8Array(received);
            let off = 0;
            for (const c of chunks) { merged.set(c, off); off += c.byteLength; }
            buf = merged.buffer;
          } else {
            buf = await res.arrayBuffer();
          }
          if (onProgress) onProgress("ブラウザ内で AES-256-GCM 復号中...");
          const dv = new DataView(buf);
          const u8 = new Uint8Array(buf);
          if (String.fromCharCode(u8[0], u8[1], u8[2], u8[3]) !== "GPEN") {
            throw new Error("暗号化フォーマット不正");
          }
          const iters = dv.getUint32(4, false);
          const fSalt = u8.subarray(8, 24);
          const fIv = u8.subarray(24, 36);
          const fCt = u8.subarray(36);
          const fKey = await crypto.subtle.deriveKey(
            { name: "PBKDF2", salt: fSalt, iterations: iters, hash: "SHA-256" },
            keyMaterial,
            { name: "AES-GCM", length: 256 },
            false,
            ["decrypt"]
          );
          const plainZip = await crypto.subtle.decrypt({ name: "AES-GCM", iv: fIv }, fKey, fCt);
          const blobUrl = URL.createObjectURL(new Blob([plainZip], { type: "application/zip" }));
          const a = document.createElement("a");
          a.href = blobUrl;
          a.download = saveFilename;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(blobUrl), 30000);
          if (onProgress) onProgress(`復号完了・${saveFilename} の保存を開始しました`);
        };

        // Zero-dependency browser-side STORE ZIP builder for instant export of decrypted text, JSON, and all assets
        const crcTable = new Uint32Array(256);
        for (let n = 0; n < 256; n++) {
          let c = n;
          for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
          crcTable[n] = c >>> 0;
        }
        function crc32Bytes(u8) {
          let c = 0xffffffff;
          for (let i = 0; i < u8.length; i++) c = crcTable[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
          return (c ^ 0xffffffff) >>> 0;
        }
        function buildStoreZip(entries) {
          const te = new TextEncoder();
          const localParts = [];
          const cdParts = [];
          let offset = 0;
          for (const ent of entries) {
            const nameU8 = te.encode(ent.name);
            const dataU8 = ent.bytes;
            const crc = crc32Bytes(dataU8);
            const lh = new Uint8Array(30 + nameU8.length);
            const ldv = new DataView(lh.buffer);
            ldv.setUint32(0, 0x04034b50, true);
            ldv.setUint16(4, 20, true);
            ldv.setUint16(6, 0x0800, true);
            ldv.setUint16(8, 0, true);
            ldv.setUint32(14, crc, true);
            ldv.setUint32(18, dataU8.length, true);
            ldv.setUint32(22, dataU8.length, true);
            ldv.setUint16(26, nameU8.length, true);
            lh.set(nameU8, 30);
            localParts.push(lh, dataU8);

            const cd = new Uint8Array(46 + nameU8.length);
            const cdv = new DataView(cd.buffer);
            cdv.setUint32(0, 0x02014b50, true);
            cdv.setUint16(4, 20, true);
            cdv.setUint16(6, 20, true);
            cdv.setUint16(8, 0x0800, true);
            cdv.setUint16(10, 0, true);
            cdv.setUint32(16, crc, true);
            cdv.setUint32(20, dataU8.length, true);
            cdv.setUint32(24, dataU8.length, true);
            cdv.setUint16(28, nameU8.length, true);
            cdv.setUint32(42, offset, true);
            cd.set(nameU8, 46);
            cdParts.push(cd);
            offset += lh.length + dataU8.length;
          }
          const cdSize = cdParts.reduce((s, a) => s + a.length, 0);
          const eocd = new Uint8Array(22);
          const edv = new DataView(eocd.buffer);
          edv.setUint32(0, 0x06054b50, true);
          edv.setUint16(8, entries.length, true);
          edv.setUint16(10, entries.length, true);
          edv.setUint32(12, cdSize, true);
          edv.setUint32(16, offset, true);
          return new Blob([...localParts, ...cdParts, eocd], { type: "application/zip" });
        }

        window.__EXPORT_DECRYPTED_REPORT_ZIP__ = async function(onProgress) {
          if (onProgress) onProgress("復号済み文面・データ・全552画像をZIP化中...");
          const te = new TextEncoder();
          const restoredHtml = manifest.raw_index_html || (
            '<!DOCTYPE html>\\n<html lang="ja">\\n<head><meta charset="UTF-8"><title>' +
            (manifest.title || "技術検証レポート") +
            '</title><link rel="stylesheet" href="style.css"></head>\\n<body>\\n' +
            manifest.body_html.replace(/data-enc-src="assets\\//g, 'src="assets/') +
            '\\n<script src="app.js"><' + '/script>\\n</body>\\n</html>\\n'
          );
          const entries = [
            { name: "docs/index.html", bytes: te.encode(restoredHtml) },
            { name: "docs/style.css", bytes: te.encode(manifest.css) },
            { name: "docs/app.js", bytes: te.encode(manifest.js) },
            { name: "docs/data/benchmark_data.json", bytes: te.encode(JSON.stringify(manifest.data, null, 2)) },
          ];
          if (manifest.readme_md) entries.push({ name: "README.md", bytes: te.encode(manifest.readme_md) });
          if (manifest.codex_guide_md) entries.push({ name: "CODEX_EVAL_GUIDE.md", bytes: te.encode(manifest.codex_guide_md) });
          for (const f of manifest.files) {
            const slice = pBytes.subarray(blobBase + f.offset, blobBase + f.offset + f.size);
            entries.push({ name: "docs/" + f.path, bytes: slice });
          }
          const zipBlob = buildStoreZip(entries);
          const url = URL.createObjectURL(zipBlob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "gunpla_report_text_and_images.zip";
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 30000);
          const mb = (zipBlob.size / 1048576).toFixed(1);
          if (onProgress) onProgress(`完了：${entries.length} ファイル（${mb} MB）の保存を開始しました`);
        };

        // Swap styles & mount decrypted report
        const lockStyle = document.getElementById("lock-style");
        if (lockStyle) lockStyle.remove();
        const styleEl = document.createElement("style");
        styleEl.textContent = manifest.css;
        document.head.appendChild(styleEl);
        document.title = manifest.title || "技術検証レポート";

        document.body.innerHTML = manifest.body_html;

        // Attach decrypted Blob URLs without triggering any network requests to assets/
        document.querySelectorAll('img[data-enc-src]').forEach((img) => {
          const orig = img.getAttribute("data-enc-src");
          if (assetMap[orig]) img.src = assetMap[orig];
          img.removeAttribute("data-enc-src");
        });

        // Add subtle Lock button to topbar for shared PCs (visible on all report tabs)
        const topbarInner = document.querySelector(".topbar-inner");
        if (topbarInner) {
          const lockBtn = document.createElement("button");
          lockBtn.type = "button";
          lockBtn.textContent = "ロック";
          lockBtn.style.cssText = "margin-left:6px;padding:4px 10px;font-size:0.75rem;font-weight:600;color:var(--ink-secondary);background:var(--surface-alt);border:1px solid var(--border);border-radius:4px;cursor:pointer;white-space:nowrap;font-family:inherit;flex-shrink:0;";
          lockBtn.addEventListener("click", () => {
            try { sessionStorage.removeItem(SESSION_KEY); } catch (_) {}
            location.reload();
          });
          topbarInner.appendChild(lockBtn);
        }

        // Execute decrypted interactive report script
        const scriptEl = document.createElement("script");
        scriptEl.textContent = manifest.js;
        document.body.appendChild(scriptEl);
      } catch (err) {
        if (err && err.message === "WRONG_PASSWORD") {
          try { sessionStorage.removeItem(SESSION_KEY); } catch (_) {}
          setStatus("パスワードが正しくありません。大文字・小文字や前後の空白を確認してください。", true);
          pwInput.select();
        } else {
          setStatus(err.message || "復号に失敗しました。", true);
        }
        unlockBtn.disabled = false;
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const pw = pwInput.value.trim();
      if (!pw) return;
      decryptAndMount(pw);
    });

    // Auto-unlock if password is saved in current tab's sessionStorage
    try {
      const saved = sessionStorage.getItem(SESSION_KEY);
      if (saved) {
        pwInput.value = saved;
        decryptAndMount(saved);
      }
    } catch (_) {}
  })();
  </script>
</body>
</html>
"""


def build_encrypted(out_dir: Path, password: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    index_html = (DOCS_DIR / "index.html").read_text(encoding="utf-8")
    css_text = (DOCS_DIR / "style.css").read_text(encoding="utf-8")
    js_text = (DOCS_DIR / "app.js").read_text(encoding="utf-8")
    data_obj = json.loads((DOCS_DIR / "data" / "benchmark_data.json").read_text(encoding="utf-8"))

    title_m = re.search(r"<title>(.*?)</title>", index_html, re.S)
    title = title_m.group(1).strip() if title_m else "ガンプラ画像特定Webアプリ 精度検証レポート"

    body_m = re.search(r"<body[^>]*>(.*)</body>", index_html, re.S)
    if not body_m:
        raise RuntimeError("Could not extract <body> from docs/index.html")
    body_html = re.sub(r'<script\s+src="app\.js"\s*></script>', "", body_m.group(1)).strip()
    body_html = body_html.replace('src="assets/', 'data-enc-src="assets/')

    # Collect all assets under docs/assets/
    assets_root = DOCS_DIR / "assets"
    file_entries = []
    raw_chunks = []
    offset = 0
    for p in sorted(assets_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(DOCS_DIR).as_posix()
        blob = p.read_bytes()
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        file_entries.append({"path": rel, "mime": mime, "offset": offset, "size": len(blob)})
        raw_chunks.append(blob)
        offset += len(blob)

    readme_p = ROOT / "README.md"
    codex_p = ROOT / "CODEX_EVAL_GUIDE.md"
    manifest = {
        "title": title,
        "raw_index_html": index_html,
        "readme_md": readme_p.read_text(encoding="utf-8") if readme_p.exists() else "",
        "codex_guide_md": codex_p.read_text(encoding="utf-8") if codex_p.exists() else "",
        "css": css_text,
        "body_html": body_html,
        "js": js_text,
        "data": data_obj,
        "files": file_entries,
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    plaintext = struct.pack(">I", len(manifest_bytes)) + manifest_bytes + b"".join(raw_chunks)

    salt = secrets.token_bytes(16)
    iv = secrets.token_bytes(12)
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=ITERATIONS,
    )
    key = kdf.derive(password.encode("utf-8"))
    ciphertext = AESGCM(key).encrypt(iv, plaintext, None)

    enc_payload = b"GPEN" + struct.pack(">I", ITERATIONS) + salt + iv + ciphertext
    (out_dir / "payload.enc").write_bytes(enc_payload)
    (out_dir / "index.html").write_text(LOCK_HTML, encoding="utf-8")
    (out_dir / "favicon.svg").write_bytes((DOCS_DIR / "favicon.svg").read_bytes())
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    (out_dir / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")

    print(
        f"Encrypted bundle built in {out_dir}:\n"
        f"  - Packed {len(file_entries)} asset files + HTML/CSS/JS/JSON\n"
        f"  - Plaintext size: {len(plaintext) / (1024*1024):.2f} MB\n"
        f"  - payload.enc size: {len(enc_payload) / (1024*1024):.2f} MB (AES-256-GCM, PBKDF2-SHA256 {ITERATIONS:,} iters)"
    )


def main():
    if len(sys.argv) < 2:
        print("Usage: REPORT_PASSWORD='...' python3 scripts/build_encrypted_site.py <output_dir>", file=sys.stderr)
        sys.exit(1)
    pw = os.environ.get("REPORT_PASSWORD", "").strip()
    if len(pw) < 8:
        print("Error: REPORT_PASSWORD env var must be at least 8 characters.", file=sys.stderr)
        sys.exit(1)
    build_encrypted(Path(sys.argv[1]), pw)


if __name__ == "__main__":
    main()
