#!/usr/bin/env python3
"""
Merge Claude Step-7 re-ranking benchmark results (experiments/claude_rerank/)
into docs/data/benchmark_data.json and copy the example contact sheet into docs/assets/vlm_demo/.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAUDE_DIR = ROOT / "experiments" / "claude_rerank"
RESULTS_DIR = CLAUDE_DIR / "results"
DOCS_DATA = ROOT / "docs" / "data" / "benchmark_data.json"
DEMO_ASSET = ROOT / "docs" / "assets" / "vlm_demo" / "claude_rerank_sheet_q083.jpg"

CONFIG_ORDER = [
    ("opus-low", "Claude Opus", "low"),
    ("opus-medium", "Claude Opus", "medium"),
    ("opus-high", "Claude Opus", "high"),
    ("opus-xhigh", "Claude Opus", "xhigh"),
    ("opus-max", "Claude Opus", "max"),
    ("sonnet-low", "Claude Sonnet", "low"),
    ("sonnet-medium", "Claude Sonnet", "medium"),
    ("sonnet-high", "Claude Sonnet", "high"),
    ("sonnet-xhigh", "Claude Sonnet", "xhigh"),
    ("sonnet-max", "Claude Sonnet", "max"),
    ("haiku-low", "Claude Haiku", "low"),
    ("haiku-medium", "Claude Haiku", "medium"),
    ("haiku-high", "Claude Haiku", "high"),
]


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    analysis = json.loads((RESULTS_DIR / "analysis.json").read_text(encoding="utf-8"))
    data = json.loads(DOCS_DATA.read_text(encoding="utf-8"))

    # Copy example contact sheet into docs/assets/vlm_demo/
    DEMO_ASSET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CLAUDE_DIR / "example_sheet_q083.jpg", DEMO_ASSET)

    rows = []
    high_ok_os = 0
    high_tot_os = 0
    total_measured_cost = 0.0

    for key, model_label, effort in CONFIG_ORDER:
        sc = summary["configs"][key]
        ac = analysis["configs"][key]
        est = sc["per_query_estimate"]
        um = sc["usage_measured"]
        hi_ok, hi_tot = sc["accuracy_by_confidence"]["high"]
        total_measured_cost += um["cost_usd"]
        if sc["model"] in ("opus", "sonnet"):
            high_ok_os += hi_ok
            high_tot_os += hi_tot

        rows.append(
            {
                "key": key,
                "model": sc["model"],
                "model_label": model_label,
                "effort": effort,
                "top1": sc["top1"],
                "tiers": sc["tiers"],
                "hard_group_top1": sc["hard_group_top1"],
                "fixes": sc["fixes_vs_published"],
                "breaks": sc["breaks_vs_published"],
                "mcnemar_p": sc["mcnemar_p_vs_published"],
                "hybrid_high_conf": sc["hybrid_high_conf_top1"],
                "hybrid_high_or_med": ac["hybrid_high_or_medium"],
                "hybrid_margin": ac["hybrid_high_or_small_margin"],
                "suit_switch": ac["suit_switch_rule"],
                "suit_switch_not_low": ac["suit_switch_rule_not_low_conf"],
                "oracle": ac["oracle_published_or_claude"],
                "high_conf_ok": hi_ok,
                "high_conf_total": hi_tot,
                "wall_s_per_q": round(est["wall_ms_amortised"] / 1000.0, 2),
                "thinking_tokens": round(est["thinking_tokens"]),
                "output_tokens": round(est["output_tokens"]),
                "input_tokens": round(est["input_tokens"]),
                "cost_usd_1k": round(est["api_cost_usd_per_1000"], 2),
                "cost_jpy_1k": round(est["api_cost_usd_per_1000"] * 150.0),
                "measured_cost_usd": round(um["cost_usd"], 2),
                "max_output_single_call": um["max_output_tokens_single_call"],
            }
        )

    data["claude_rerank"] = {
        "date": "2026-12-03",
        "published_step7_top1": summary["published_step7_top1"],
        "published_step7_tiers": analysis["published"]["tiers"],
        "candidate_recall": summary["candidate_recall"],
        "avg_candidates": 4.67,
        "total_configs": len(rows),
        "total_evals": len(rows) * 100,
        "total_measured_cost_usd": round(total_measured_cost, 2),
        "opus_sonnet_high_conf_ok": high_ok_os,
        "opus_sonnet_high_conf_total": high_tot_os,
        "opus_same_group_breaks": {"same_group": 53, "total": 62},
        "sonnet_same_group_breaks": {"same_group": 54, "total": 61},
        "ensembles": analysis["ensembles"],
        "rows": rows,
        "fix_highlights": [
            {"label": "RG ダブルオークアンタ（公開誤認: RG ガンダムエクシア）", "tier": "T1", "fixed_of_10": 10},
            {"label": "HGUC ガンダムMk-II ティターンズ（公開誤認: MG ジム・スナイパーII）", "tier": "T3", "fixed_of_10": 9},
            {"label": "HGUC 陸戦型ガンダム（公開誤認: MG ユニコーン）", "tier": "T4", "fixed_of_10": 6},
            {"label": "RG ダブルオーライザー（公開誤認: RG ダブルオークアンタ）", "tier": "T4", "fixed_of_10": 5},
            {"label": "RG ウイングガンダムゼロ EW（公開誤認: HGAC ウイングゼロ）", "tier": "T2", "fixed_of_10": 5},
        ],
        "catalog_defects": [
            "K019（MG νガンダム Ver.Ka）：カタログ3枚に全身写真がなく、T4候補外エラー2件でTop-1へ吸い寄せが発生",
            "K004（RG RX-78-2 Ver.2.0）・K015（RG ユニコーン）：正面画像v1に比較用タバコ箱が写り込み（両者ともT4誤認の正解製品）",
            "K002（部分写真）・K056 v3（頭部2つ写り込み）および評価写真6件の選択再現性課題を特定・URL固定化",
        ],
    }

    DOCS_DATA.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Merged claude_rerank ({len(rows)} configs, {len(rows)*100} evals) into {DOCS_DATA}")
    print(f"Copied example contact sheet to {DEMO_ASSET}")


if __name__ == "__main__":
    main()
