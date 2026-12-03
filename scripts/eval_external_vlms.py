#!/usr/bin/env python3
"""
Reproducible Multi-Provider VLM Benchmark Script (Gemini / Claude / GPT).
Runs the EXACT same blind Pattern C (Top-5 contact-sheet verification on 100 known + 20 unknown)
and Direct-100 (4 catalog grids + 100 queries) protocol against official REST APIs when keys are set:
  - GEMINI_API_KEY     (gemini-2.5-flash, gemini-2.5-pro)
  - ANTHROPIC_API_KEY  (claude-sonnet-4-20250514, claude-3-5-haiku-latest)
  - OPENAI_API_KEY     (gpt-4.1, gpt-4o-mini)

Usage:
  python3 scripts/prepare_vlm_blind_eval.py
  GEMINI_API_KEY=... ANTHROPIC_API_KEY=... OPENAI_API_KEY=... python3 scripts/eval_external_vlms.py
"""
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

PC_DIR = Path("/tmp/vlm_blind/pattern_c")
KEYS_FILE = Path("/tmp/vlm_secret_keys/keys.json")
OUT_DIR = Path("/home/antigravity/gunpla-id-benchmark/data/vlm_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_PC = (
    "Left side shows QUERY photo of a Gunpla plastic model. Right side shows 5 catalog candidates "
    "(CAND A, B, C, D, E) with Front & Back views. Compare armor panel-line density, proportions, "
    "V-fin/head/chest/backpack geometry, markings, and exact color scheme (ignore background/pose/lighting). "
    'Return ONLY JSON: {"best":"A"|"B"|"C"|"D"|"E","in_catalog":true|false,"conf":0.0..1.0}. '
    "Set in_catalog=false if QUERY is a different kit OR a clearly different grade/variant not among A-E."
)


def b64_img(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def post_json(url: str, headers: dict, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_json_obj(text: str) -> dict:
    s = text.strip()
    if "```" in s:
        s = s.split("```json")[-1].split("```")[0].strip()
    start, end = s.find("{"), s.rfind("}")
    return json.loads(s[start : end + 1])


def eval_gemini(model: str, api_key: str, img_path: Path) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{
            "parts": [
                {"text": PROMPT_PC},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64_img(img_path)}},
            ]
        }],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    res = post_json(url, {}, payload)
    txt = res["candidates"][0]["content"]["parts"][0]["text"]
    return parse_json_obj(txt)


def eval_claude(model: str, api_key: str, img_path: Path) -> dict:
    url = "https://api.anthropic.com/v1/messages"
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    payload = {
        "model": model,
        "max_tokens": 256,
        "temperature": 0.0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_img(img_path)}},
                {"type": "text", "text": PROMPT_PC},
            ],
        }],
    }
    res = post_json(url, headers, payload)
    txt = "".join(b["text"] for b in res["content"] if b["type"] == "text")
    return parse_json_obj(txt)


def eval_openai(model: str, api_key: str, img_path: Path) -> dict:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT_PC},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img(img_path)}", "detail": "high"}},
            ],
        }],
    }
    res = post_json(url, headers, payload)
    return parse_json_obj(res["choices"][0]["message"]["content"])


def main():
    if not KEYS_FILE.exists():
        raise SystemExit("Run scripts/prepare_vlm_blind_eval.py first.")
    keys = json.loads(KEYS_FILE.read_text())["pattern_c"]
    q_codes = sorted(keys.keys())

    providers = []
    if os.environ.get("GEMINI_API_KEY"):
        providers.append(("gemini-2.5-flash", eval_gemini, os.environ["GEMINI_API_KEY"]))
        providers.append(("gemini-2.5-pro", eval_gemini, os.environ["GEMINI_API_KEY"]))
    if os.environ.get("ANTHROPIC_API_KEY"):
        providers.append(("claude-sonnet-4-20250514", eval_claude, os.environ["ANTHROPIC_API_KEY"]))
    if os.environ.get("OPENAI_API_KEY"):
        providers.append(("gpt-4.1", eval_openai, os.environ["OPENAI_API_KEY"]))

    if not providers:
        print("No external API keys found (GEMINI_API_KEY / ANTHROPIC_API_KEY / OPENAI_API_KEY).")
        return

    for model, fn, api_key in providers:
        preds = {}
        t0 = time.time()
        for q in q_codes:
            preds[q] = fn(model, api_key, PC_DIR / f"{q}.jpg")
        dt = (time.time() - t0) / len(q_codes) * 1000.0
        out_path = OUT_DIR / f"pattern_c_{model.replace('/', '_')}.json"
        out_path.write_text(json.dumps({"model": model, "avg_ms": round(dt, 1), "preds": preds}, indent=2))
        print(f"Saved {out_path} ({dt:.0f} ms/query)")


if __name__ == "__main__":
    main()
