#!/usr/bin/env python3
"""
Standalone Multi-Provider VLM Benchmark Runner (OpenAI GPT / Anthropic Claude / Google Gemini)
for the Gunpla 100-Catalog x 100-Eval (+20 Unknown) Identification Benchmark.

Zero third-party packages required (Python 3.9+ standard library only!).
Supports resuming from partial runs, parallel workers, real API latency & token tracking,
and automatic Top-1 / Tier (T1-T4) / Hard-57 / Hybrid-45% / Open-Set AUROC scoring.

Examples:
  # 1) Evaluate OpenAI GPT-4.1 on Raw+BG Pattern C sheets (120 sheets)
  OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant raw_bg

  # 2) Evaluate OpenAI GPT-4.1 on Red-Contour+BG sheets (compare against Raw+BG!)
  OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant contour_line

  # 3) Evaluate OpenAI GPT-4.1 on Red-Contour+DimmedBG sheets
  OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant contour_dim_bg

  # 4) Quick smoke test on first 10 sheets before running all 120
  OPENAI_API_KEY="sk-..." python3 run_gpt_eval.py --provider openai --model gpt-4.1 --variant raw_bg --limit 10

  # 5) Score already-saved JSON results (including Adaptive Contour combination if both raw_bg & contour_line exist)
  python3 run_gpt_eval.py --score-only results/openai_gpt-4.1_raw_bg.json
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROMPT_BASE = (
    "You are an expert Gundam plastic model (Gunpla: HG / RG / MG / PG) visual identifier.\n"
    "Left side shows the QUERY photo. Right side shows 5 catalog candidates (CAND A, B, C, D, E) with Front & Back views.\n"
    "{contour_note}"
    "Compare strictly by visual evidence of the model kit itself (ignore background, lighting tint, pose, stand):\n"
    "- Head V-fin, faceplate, chest vents, shoulders, proportions\n"
    "- Panel-line density, color separation, decals (RG/MG have finer detail & markings than HG of the same MS)\n"
    "- Backpack, wings, shield, weapons (match rear queries to Back view)\n"
    "- Exact color scheme\n"
    "Some queries are OUT-OF-CATALOG (a different MS OR a clearly different grade/variant not among A-E).\n"
    'Return ONLY a JSON object: {"best": "A"|"B"|"C"|"D"|"E", "in_catalog": true|false, "conf": 0.00..1.00}\n'
    "Set in_catalog=false and low conf (<0.20) if QUERY does not truly match any of A-E."
)

CONTOUR_NOTES = {
    "raw_bg": "",
    "contour_line": "NOTE: The target Gunpla in the QUERY panel is outlined in red while keeping its surrounding background. Focus on the kit inside the red outline (ignore the red stroke itself).\n",
    "contour_dim_bg": "NOTE: The target Gunpla in the QUERY panel is outlined in red with its surrounding background dimmed/softened. Focus on the kit inside the red outline (ignore the red stroke itself).\n",
}

# Approximate reference USD rates per 1M tokens (input, output) for cost estimation (1 USD = 150 JPY)
MODEL_RATES_USD = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o4-mini": (1.10, 4.40),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
}


def b64_jpeg(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def parse_json_obj(text: str) -> dict:
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        for p in parts:
            p2 = p.strip()
            if p2.startswith("json"):
                p2 = p2[4:].strip()
            if p2.startswith("{") and p2.endswith("}"):
                s = p2
                break
    i0, i1 = s.find("{"), s.rfind("}")
    obj = json.loads(s[i0 : i1 + 1])
    best = str(obj.get("best", "A")).strip().upper()[:1]
    if best not in ("A", "B", "C", "D", "E"):
        best = "A"
    return {
        "best": best,
        "in_catalog": bool(obj.get("in_catalog", True)),
        "conf": max(0.0, min(1.0, float(obj.get("conf", 0.5)))),
    }


def post_json(url: str, headers: dict, payload: dict, timeout: int = 90) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503) and attempt < 3:
                wait = 2.0 * (2 ** attempt)
                print(f"  [retry {attempt+1}] HTTP {e.code}, sleeping {wait:.0f}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body[:400]}") from e
        except Exception:
            if attempt < 3:
                time.sleep(2.0 * (2 ** attempt))
                continue
            raise


def call_provider(provider: str, model: str, api_key: str, img_path: Path, prompt: str, detail: str = "high") -> dict:
    t0 = time.perf_counter()
    img_b64 = b64_jpeg(img_path)

    if provider == "openai":
        url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {
            "model": model,
            "response_format": {"type": "json_object"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": detail}},
                ],
            }],
        }
        if not model.startswith(("o1", "o3", "o4", "gpt-5")):
            payload["temperature"] = 0.0
        res = post_json(url, headers, payload)
        txt = res["choices"][0]["message"]["content"]
        usage = res.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        payload = {
            "model": model,
            "max_tokens": 256,
            "temperature": 0.0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        res = post_json(url, headers, payload)
        txt = "".join(b["text"] for b in res["content"] if b.get("type") == "text")
        usage = res.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        res = post_json(url, {}, payload)
        txt = res["candidates"][0]["content"]["parts"][0]["text"]
        usage = res.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    pred = parse_json_obj(txt)
    return {**pred, "latency_ms": round(dt_ms, 1), "in_tokens": in_tok, "out_tokens": out_tok}


def roc_auc_pure(y_true: list[int], y_score: list[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC without requiring scikit-learn."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def score_predictions(preds: dict, pc_keys: dict, meta_by_id: dict, model_name: str = "") -> dict:
    def eval_mode(use_hybrid: bool):
        hit, n_k, h_hit, h_tot, same_ms = 0, 0, 0, 0, 0
        tiers = {}
        for q, p in preds.items():
            k = pc_keys.get(q)
            if not k or k["kind"] != "known":
                continue
            n_k += 1
            pred_id = k["letter_map"][p["best"]] if (not use_hybrid or k["base_margin"] < 0.025) else k["step7_top1_id"]
            ok = pred_id == k["true_id"]
            hit += int(ok)
            tiers.setdefault(k["eval_tier"], []).append(ok)
            if k.get("is_hard_group"):
                h_tot += 1
                h_hit += int(ok)
                if not ok and meta_by_id[pred_id]["group"] == k["group"]:
                    same_ms += 1
        return {
            "n_known": n_k,
            "top1": round(hit / max(1, n_k) * 100.0, 1),
            "tiers": {t: round(sum(v) / len(v) * 100.0, 1) for t, v in sorted(tiers.items())},
            "hard57": round(h_hit / max(1, h_tot) * 100.0, 1),
            "same_ms_wrong_grade": same_ms,
        }

    always = eval_mode(False)
    hyb45 = eval_mode(True)

    k_scores, u_scores, u_easy, u_hard = [], [], [], []
    u_rej = 0
    lats, ins, outs = [], [], []
    for q, p in preds.items():
        k = pc_keys.get(q)
        if not k:
            continue
        lats.append(p.get("latency_ms", 0.0))
        ins.append(p.get("in_tokens", 0))
        outs.append(p.get("out_tokens", 0))
        c = float(p["conf"])
        if k["kind"] == "known":
            k_scores.append(c)
        else:
            u_scores.append(c)
            if k.get("difficulty") == "HARD_UNK":
                u_hard.append(c)
            else:
                u_easy.append(c)
            if not p["in_catalog"]:
                u_rej += 1

    auc_all = roc_auc_pure([1] * len(k_scores) + [0] * len(u_scores), k_scores + u_scores)
    auc_easy = roc_auc_pure([1] * len(k_scores) + [0] * len(u_easy), k_scores + u_easy)
    auc_hard = roc_auc_pure([1] * len(k_scores) + [0] * len(u_hard), k_scores + u_hard)

    avg_ms = sum(lats) / max(1, len(lats))
    avg_in = sum(ins) / max(1, len(ins))
    avg_out = sum(outs) / max(1, len(outs))
    r_in, r_out = MODEL_RATES_USD.get(model_name, (0.0, 0.0))
    cost_1k_jpy = ((avg_in * r_in + avg_out * r_out) / 1_000_000.0) * 1000.0 * 150.0

    return {
        "always_on": always,
        "hybrid_45pct": hyb45,
        "open_set": {
            "n_unknown": len(u_scores),
            "auroc": round(auc_all, 4),
            "easy_unk_auroc": round(auc_easy, 4),
            "hard_unk_auroc": round(auc_hard, 4),
            "unk_rejected": u_rej,
        },
        "perf": {
            "avg_latency_sec": round(avg_ms / 1000.0, 2),
            "avg_in_tokens": round(avg_in, 1),
            "avg_out_tokens": round(avg_out, 1),
            "est_cost_1k_jpy": round(cost_1k_jpy, 1),
            "est_cost_1k_hybrid45_jpy": round(cost_1k_jpy * 0.45, 1),
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Run or score GPT / Claude / Gemini blind Pattern C Gunpla benchmark.")
    ap.add_argument("--provider", choices=["openai", "anthropic", "gemini"], default="openai")
    ap.add_argument("--model", default="gpt-4.1", help="Model name (e.g. gpt-4.1, gpt-4o, claude-sonnet-4-20250514, gemini-2.5-flash)")
    ap.add_argument("--variant", choices=["raw_bg", "contour_line", "contour_dim_bg"], default="raw_bg")
    ap.add_argument("--detail", choices=["high", "low", "auto"], default="high", help="OpenAI vision image detail")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent API requests")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for quick test (0 = all 120 sheets)")
    ap.add_argument("--root", type=Path, default=Path("."), help="Directory containing meta/ and sheets_*/")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: results/<provider>_<model>_<variant>.json)")
    ap.add_argument("--score-only", type=Path, default=None, help="Score an existing saved result JSON without calling API")
    args = ap.parse_args()

    keys_all = json.loads((args.root / "meta" / "pattern_c_keys.json").read_text(encoding="utf-8"))
    meta = json.loads((args.root / "meta" / "dataset_meta.json").read_text(encoding="utf-8"))
    meta_by_id = {m["id"]: m for m in meta["catalog"]}

    if args.score_only:
        saved = json.loads(args.score_only.read_text(encoding="utf-8"))
        variant = saved["variant"]
        report = score_predictions(saved["preds"], keys_all[variant], meta_by_id, saved.get("model", ""))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    env_map = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
    api_key = os.environ.get(env_map[args.provider], "").strip()
    if not api_key:
        raise SystemExit(f"Please set {env_map[args.provider]} environment variable first.")

    sheets_dir = args.root / f"sheets_{args.variant}"
    if not sheets_dir.exists():
        raise SystemExit(
            f"Sheet directory {sheets_dir} not found.\n"
            f"If you downloaded Pack A/B instead of Pack C, run: python3 build_blind_sheets.py"
        )

    out_path = args.out or (args.root / "results" / f"{args.provider}_{args.model.replace('/', '_')}_{args.variant}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds = {}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        preds = old.get("preds", {})
        print(f"Resuming from {out_path} ({len(preds)} already done)")

    pc_keys = keys_all[args.variant]
    q_codes = sorted(pc_keys.keys())
    if args.limit > 0:
        q_codes = q_codes[: args.limit]
    todo = [q for q in q_codes if q not in preds]

    prompt = PROMPT_BASE.format(contour_note=CONTOUR_NOTES[args.variant])
    print(f"Running {args.provider}/{args.model} on variant={args.variant} ({len(todo)} remaining / {len(q_codes)} total, workers={args.workers})...")

    t_start = time.time()
    done_cnt = len(preds)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {
            ex.submit(call_provider, args.provider, args.model, api_key, sheets_dir / f"{q}.jpg", prompt, args.detail): q
            for q in todo
        }
        for fut in as_completed(fut_map):
            q = fut_map[fut]
            try:
                preds[q] = fut.result()
            except Exception as e:
                print(f"  [ERROR] {q}: {e}", file=sys.stderr)
                continue
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(q_codes):
                out_path.write_text(json.dumps({
                    "provider": args.provider, "model": args.model, "variant": args.variant, "preds": preds
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  [{done_cnt}/{len(q_codes)}] elapsed={time.time()-t_start:.1f}s (last={q}, {preds[q]['latency_ms']:.0f}ms, in={preds[q]['in_tokens']}, out={preds[q]['out_tokens']})")

    report = score_predictions(preds, pc_keys, meta_by_id, args.model)
    out_path.write_text(json.dumps({
        "provider": args.provider, "model": args.model, "variant": args.variant, "summary": report, "preds": preds
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    a, h, o, pf = report["always_on"], report["hybrid_45pct"], report["open_set"], report["perf"]
    print("\n" + "=" * 76)
    print(f"RESULT: {args.provider} / {args.model} ({args.variant})")
    print(f"  Always-On Top-1 : {a['top1']:5.1f}%  (T1={a['tiers'].get('T1_pose',0):.0f} T2={a['tiers'].get('T2_closeup',0):.0f} T3={a['tiers'].get('T3_wild_bg',0):.0f} T4={a['tiers'].get('T4_hard_deg',0):.0f} | Hard-57={a['hard57']:.1f}% | SameMS err={a['same_ms_wrong_grade']})")
    print(f"  Hybrid-45% Top-1: {h['top1']:5.1f}%  (Step 7 + VLM when Margin < 0.025)")
    print(f"  Open-Set AUROC  : {o['auroc']:.4f} (Easy={o['easy_unk_auroc']:.3f} / Hard={o['hard_unk_auroc']:.3f} | Unknown rejected={o['unk_rejected']}/{o['n_unknown']})")
    print(f"  Speed & Tokens  : {pf['avg_latency_sec']:.2f}s/q | In={pf['avg_in_tokens']:.0f} tok / Out={pf['avg_out_tokens']:.0f} tok")
    print(f"  Est Cost (/1k q): ¥{pf['est_cost_1k_jpy']:.0f} (Always-On) / ¥{pf['est_cost_1k_hybrid45_jpy']:.0f} (Hybrid 45%)")
    print(f"Saved full predictions & summary to: {out_path}")
    print("=" * 76)


if __name__ == "__main__":
    main()
