#!/usr/bin/env python3
"""Claude Code を通さず、Messages API に1問1リクエストで直接送る（標準ライブラリのみ）。
システムプロンプト、ツール、他の問題、会話の履歴は一切渡さない。渡すのはシート画像1枚と指示文だけ。
使い方: run_direct.py <作業フォルダ> <build_sheets.py の報告JSON>
  results/<run>/<suite>.jsonl  1リクエスト1行（回答、応答モデル、トークン数、費用、秒数）。途中から続けられる
  results/<run>/status.json    実行の結果と費用の合計"""
import base64, json, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
MODEL, EFFORT, BUDGET, JPY = CFG["model"], CFG["effort"], CFG["budget_usd"], CFG["usd_jpy"]
# 公式単価（USD / 100万トークン、2026-12-28 確認 https://platform.claude.com/docs/en/about-claude/pricing）
PRICE = {"claude-opus-5-6": dict(input=4.0, output=20.0, cache_write=5.0, cache_read=0.20)}[MODEL]
BASE = os.environ.get("DIRECT_API_BASE", "https://api.anthropic.com")
KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
OUT = HERE / "results" / CFG["run"]
MAX_TOKENS, WORKERS, PILOT = 16000, 4, 3

RULES = {
    "model_id": """あなたは厳密なブラインド画像判定ワーカーです。
添付のシート画像（左: クエリ写真、右: 候補 A〜J の各3視点カタログ写真）を目視で丁寧に比較し、候補一覧 `candidates` の中からクエリに最も一致する機体・グレードを判定してください。

判定ルール:
1. `best`: 最も近い候補のアルファベット1文字（A〜J）。カタログ外と思う場合も最も近い1文字を必ず出力。
2. `in_catalog`: クエリが候補リスト内のいずれかと同一製品（同一機体かつ同一グレード/バージョン）なら true、カタログ外の別機体・未登録バリエーションなら false。
3. `confidence`: 0.00〜1.00 の連続確信度（確実に一致=0.95前後、グレードに迷い=0.60〜0.80、カタログ外=0.05〜0.35）。""",
    "parts_id": """あなたは厳密なブラインド画像判定ワーカーです。
添付のシート画像（左: 切り離し済み単体部品クエリ、右: 候補 A〜E のランナー部品切り出し）を目視で丁寧に比較し、候補一覧 `candidates` の中からクエリに最も一致する部品を判定してください。
※クエリ部品は 0〜360° 任意に回転している場合があります。色・造形・ピン穴・モールド・肉抜き形状を基準に照合してください。

判定ルール:
1. `best`: 最も近い候補のアルファベット1文字（A〜E）。カタログ外と思う場合も最も近い1文字を必ず出力。
2. `in_catalog`: クエリが候補リスト内のいずれかと同一部品なら true、候補のどれとも異なる未登録部品なら false。
3. `confidence`: 0.00〜1.00 の連続確信度（確実に一致=0.95前後、迷い=0.60〜0.80、カタログ外=0.05〜0.35）。""",
}
TAIL = "\n\ncandidates:\n{cands}\n\n出力: 次の形式の JSON だけを返してください。\n{{\"best\": \"A\", \"in_catalog\": true, \"confidence\": 0.96}}"

lock, stop = threading.Lock(), threading.Event()
state = {"spent": 0.0, "reason": None}
clean = lambda s: s.replace(KEY, "[KEY]") if KEY else s

def halt(reason):
    with lock:
        if not state["reason"]: state["reason"] = clean(reason)[:600]
    stop.set()

def cost(u):
    return (u.get("input_tokens", 0) * PRICE["input"] + u.get("output_tokens", 0) * PRICE["output"]
            + (u.get("cache_creation_input_tokens") or 0) * PRICE["cache_write"] + (u.get("cache_read_input_tokens") or 0) * PRICE["cache_read"]) / 1e6

def post(payload):
    """応答、成功した1回の秒数、待って送り直した回数を返す。混雑（429/5xx）だけ送り直す"""
    data = json.dumps(payload).encode()
    for a in range(8):
        req = urllib.request.Request(BASE + "/v1/messages", data=data, method="POST",
                                     headers={"content-type": "application/json", "x-api-key": KEY, "anthropic-version": "2023-06-01"})
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=300) as r: return json.loads(r.read()), time.perf_counter() - t, a
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            if e.code not in (429, 500, 502, 503, 504, 529) or a == 7:
                halt(f"HTTP {e.code}: {body}"); raise RuntimeError(f"HTTP {e.code}")
            ra = e.headers.get("retry-after"); time.sleep(min(90, float(ra)) if ra and ra.replace(".", "").isdigit() else min(60, 2 ** a * 2))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if a == 7: halt(f"接続失敗: {e!r}"); raise
            time.sleep(min(60, 2 ** a * 2))

def parse(text, cands):
    d = json.loads(re.findall(r"\{[^{}]*\}", text)[-1]); b = str(d["best"]).strip().upper(); c = float(d["confidence"])
    if b not in cands or not isinstance(d["in_catalog"], bool) or not 0 <= c <= 1: raise ValueError("形式外")
    return {"best": b, "in_catalog": d["in_catalog"], "confidence": c}

def ask(suite, item, sheets, f):
    img = base64.b64encode((sheets / f"{item['qid']}.jpg").read_bytes()).decode()
    text = RULES[suite] + TAIL.format(cands=json.dumps(item["candidates"], ensure_ascii=False, indent=1))
    payload = {"model": MODEL, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT}, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img}}, {"type": "text", "text": text}]}]}
    for n in (1, 2):                              # 形式外の答えの時だけ1回やり直す（両方とも費用に入れる）
        if stop.is_set(): return
        with lock:
            if state["spent"] >= BUDGET - 0.10: over = True
            else: over = False
        if over: return halt(f"費用の上限 ${BUDGET} に近づいたので止めた")
        res, sec, waits = post(payload); u = res.get("usage", {}); c = cost(u)
        out = "".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")
        try: ans, err = parse(out, item["candidates"]), None
        except Exception as e: ans, err = None, repr(e)[:200]
        row = {"qid": item["qid"], "attempt": n, "answer": ans, "error": err, "served_model": res.get("model"), "stop_reason": res.get("stop_reason"),
               "text": out[:1500], "usage": u, "usd": round(c, 6), "sec": round(sec, 2), "waits": waits, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with lock:
            state["spent"] += c; f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
        if ans: return

def rows(p): return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []

def main():
    work, report = Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True); done_suites = {}
    state["spent"] = sum(r["usd"] for p in (HERE / "results").glob("*/*.jsonl") for r in rows(p))   # 上限は過去の実行も含めた合計で見る
    if not KEY: halt("ANTHROPIC_API_KEY が渡されていない（GitHub のシークレット名を確認）")
    for suite in CFG["suites"]:
        if stop.is_set(): break
        if not report.get(suite, {}).get("ok"): done_suites[suite] = "問題シートを再現できなかったので送っていない"; continue
        items = [x for b in range(1, 5) for x in json.loads((work / "blind_input" / suite / f"batch_{b}.json").read_text(encoding="utf-8"))]
        p = OUT / f"{suite}.jsonl"; got = {r["qid"] for r in rows(p) if r["answer"]}
        todo = [x for x in items if x["qid"] not in got][: CFG["limit"] or None]; sheets = work / "blind_input" / suite / "sheets"
        with open(p, "a", encoding="utf-8") as f:
            def one(x):
                try: ask(suite, x, sheets, f)
                except Exception as e: print(suite, x["qid"], clean(repr(e))[:200], flush=True)
            for x in todo[:PILOT]: one(x)         # 最初の数問で、答えの形式と費用の見込みを確かめてから残りを送る
            f.flush(); first = [r for r in rows(p) if r["qid"] in {x["qid"] for x in todo[:PILOT]}]
            if todo and not stop.is_set():
                if not all(any(r["answer"] for r in first if r["qid"] == x["qid"]) for x in todo[:PILOT]): halt("試しの問題で、正しい形式の答えが返らなかった")
                need = state["spent"] + sum(r["usd"] for r in first) / max(1, len(todo[:PILOT])) * len(todo[PILOT:])
                if need > BUDGET: halt(f"見込み ${need:.2f} が上限 ${BUDGET} を超えるので止めた")
            if not stop.is_set():
                with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(one, todo[PILOT:]))
        R = rows(p); ok = {r["qid"] for r in R if r["answer"]}
        done_suites[suite] = {"questions": len(items), "answered": len(ok), "requests": len(R), "usd": round(sum(r["usd"] for r in R), 4), "served_models": sorted({r["served_model"] for r in R})}
    S = {"run": CFG["run"], "model": MODEL, "effort": EFFORT, "suites": done_suites, "stopped": state["reason"], "total_usd_all_runs": round(state["spent"], 4),
         "total_jpy_all_runs": round(state["spent"] * JPY, 1), "budget_usd": BUDGET, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "status.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(S, ensure_ascii=False, indent=1))

if __name__ == "__main__": main()
