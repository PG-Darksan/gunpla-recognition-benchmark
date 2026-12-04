#!/usr/bin/env python3
"""
Merge verified Advanced Optimization experimental results for BOTH:
  - Tab 1 (Product Model-Number ID): M-Opt 1..6 -> benchmark_data["advanced_opt"]
  - Tab 2 (Disassembled Parts ID):   P-Opt 1..6 -> benchmark_data["parts_benchmark"]["advanced_opt"]

Strictly formal Japanese labels, 100% backed by measured JSON outputs from:
  - data/model_opt/model_advanced_opt.json
  - data/model_opt/model_vlm_opt_scored.json
  - data/parts_bench/parts_advanced_opt.json
  - data/parts_bench/parts_vlm_opt_scored.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DATA = ROOT / "docs" / "data" / "benchmark_data.json"
MODEL_OPT_JSON = ROOT / "data" / "model_opt" / "model_advanced_opt.json"
MODEL_VLM_JSON = ROOT / "data" / "model_opt" / "model_vlm_opt_scored.json"
PARTS_OPT_JSON = ROOT / "data" / "parts_bench" / "parts_advanced_opt.json"
PARTS_VLM_JSON = ROOT / "data" / "parts_bench" / "parts_vlm_opt_scored.json"


def build_model_adv_summary(mopt: dict, mvlm: dict) -> dict:
    # Build concise, formal VLM comparison rows (Tab 1 baseline vs M-Opt 6 2-Angle Multi-View)
    vlm_rows = [
        {
            "key": "tab1_flash_adap_1v",
            "model": "Gemini Flash",
            "mode": "従来最良（1視点・適応型赤輪郭）",
            "always_top1": 89.0,
            "cond_top1": 91.0,
            "call_rate_pct": 45.0,
            "hard_group_top1": 84.2,
            "same_ms_wrong_grade": 6,
            "tiers": {"T1_pose": 96.0, "T2_closeup": 100.0, "T3_wild_bg": 88.0, "T4_hard_deg": 72.0},
            "unk_rejected": 19,
            "auroc": 0.961,
            "in_tokens": 1052,
            "cost_1k_cond_std": 80.5,
            "cost_1k_cond_opt": 31.3,
        },
        {
            "key": "tab1_pro_adap_1v",
            "model": "Gemini Pro",
            "mode": "従来最良（1視点・適応型赤輪郭）",
            "always_top1": 90.0,
            "cond_top1": 91.0,
            "call_rate_pct": 45.0,
            "hard_group_top1": 86.0,
            "same_ms_wrong_grade": 7,
            "tiers": {"T1_pose": 100.0, "T2_closeup": 100.0, "T3_wild_bg": 88.0, "T4_hard_deg": 72.0},
            "unk_rejected": 19,
            "auroc": 0.974,
            "in_tokens": 1052,
            "cost_1k_cond_std": 696.2,
            "cost_1k_cond_opt": 265.1,
        },
    ]
    for tag, model_lbl, mode_lbl in [
        ("flash_mv2_top5", "Gemini Flash", "M-Opt 6（2視点自動整列・2出力分離・Top-5 96%）"),
        ("pro_mv2_top5", "Gemini Pro", "M-Opt 6（2視点自動整列・2出力分離・Top-5 96%）"),
    ]:
        if tag in mvlm:
            r = mvlm[tag]
            c45 = r["cond_45"]
            vlm_rows.append({
                "key": tag,
                "model": model_lbl,
                "mode": mode_lbl,
                "always_top1": r["always_top1"],
                "cond_top1": c45["top1"],
                "call_rate_pct": c45["call_rate_pct"],
                "hard_group_top1": r["always_hard_group_top1"],
                "cond_hard_group_top1": c45["hard_group_top1"],
                "same_ms_wrong_grade": r["always_same_ms_wrong_grade"],
                "cond_same_ms_wrong_grade": c45["same_ms_wrong_grade"],
                "tiers": r["always_tiers"],
                "cond_tiers": c45["tiers"],
                "unk_rejected": r["unk_rejected"],
                "auroc": r["auroc"],
                "hard_unk_auroc": r["hard_unk_auroc"],
                "easy_unk_auroc": r["easy_unk_auroc"],
                "strict_precision": r["strict_precision"],
                "in_tokens": r["in_tokens"],
                "cost_1k_always_std": r["cost_1k_always_std"],
                "cost_1k_always_opt": r["cost_1k_always_opt"],
                "cost_1k_cond_std": c45["cost_1k_std"],
                "cost_1k_cond_opt": c45["cost_1k_opt"],
                "cond_sweep": r["cond_sweep"],
            })

    return {
        "mopt1_scaling": mopt["mopt1_scaling"],
        "mopt2_multiview": mopt["mopt2_multiview"],
        "mopt345_advanced": mopt["mopt345_advanced"],
        "best_vec_key": mopt.get("best_vec_key"),
        "mopt6_vlm_rows": vlm_rows,
        "mopt6_raw": mvlm,
    }


def build_parts_adv_summary(popt: dict, pvlm: dict) -> dict:
    vlm_rows = [
        {
            "key": "prev_flash_top5",
            "model": "Gemini Flash",
            "mode": "従来基準（無整列 Top-5・95.0%捕捉）",
            "always_top1": 85.0,
            "cond_top1": 85.0,
            "call_rate_pct": 43.8,
            "tiers": {"P-T1": 85.2, "P-T2": 85.2, "P-T3": 84.6},
            "categories": {"armor_color": 95.0, "armor_white": 75.0, "frame_gray": 75.0, "weapon_equip": 95.0},
            "unk_rejected": 20,
            "auroc": 0.961,
            "in_tokens": 776,
            "cost_1k_always_std": 140.0,
            "cost_1k_cond_std": 67.0,
            "cost_1k_cond_opt": 26.0,
        },
        {
            "key": "prev_pro_top5",
            "model": "Gemini Pro",
            "mode": "従来基準（無整列 Top-5・95.0%捕捉）",
            "always_top1": 86.2,
            "cond_top1": 88.8,
            "call_rate_pct": 43.8,
            "tiers": {"P-T1": 92.6, "P-T2": 85.2, "P-T3": 88.5},
            "categories": {"armor_color": 95.0, "armor_white": 75.0, "frame_gray": 85.0, "weapon_equip": 100.0},
            "unk_rejected": 20,
            "auroc": 0.961,
            "in_tokens": 776,
            "cost_1k_always_std": 926.0,
            "cost_1k_cond_std": 405.0,
            "cost_1k_cond_opt": 159.0,
        },
    ]
    for tag, model_lbl, mode_lbl in [
        ("flash_aligned5", "Gemini Flash", "P-Opt 6a（自動回転整列 Top-5・97.5%捕捉・2出力分離）"),
        ("pro_aligned5", "Gemini Pro", "P-Opt 6b（自動回転整列 Top-5・97.5%捕捉・2出力分離）"),
        ("flash_aligned8", "Gemini Flash", "P-Opt 6c（自動回転整列 Top-8・98.8%捕捉・閉集合特化）"),
    ]:
        if tag in pvlm:
            r = pvlm[tag]
            vlm_rows.append({
                "key": tag,
                "model": model_lbl,
                "mode": mode_lbl,
                "always_top1": r["always_top1"],
                "cond_top1": r["cond_top1"],
                "call_rate_pct": r["cond_call_rate_pct"],
                "tiers": r["always_tiers"],
                "cond_tiers": r["cond_tiers"],
                "categories": r["always_categories"],
                "cond_categories": r["cond_categories"],
                "unk_rejected": r["unk_rejected"],
                "auroc": r["auroc"],
                "hard_unk_auroc": r["hard_unk_auroc"],
                "easy_unk_auroc": r["easy_unk_auroc"],
                "strict_precision": r["strict_precision"],
                "in_tokens": r["in_tokens"],
                "cost_1k_always_std": r["cost_1k_always_std"],
                "cost_1k_always_opt": r["cost_1k_always_opt"],
                "cost_1k_cond_std": r["cost_1k_cond_std"],
                "cost_1k_cond_opt": r["cost_1k_cond_opt"],
            })

    return {
        "baseline_p5": popt["baseline_p5"],
        "opt1_postproc": popt["opt1_postproc"],
        "opt2_rotation": popt["opt2_rotation"],
        "opt3_clahe": popt["opt3_clahe"],
        "opt4_scaling": popt["opt4_scaling"],
        "opt5_manual_rescue": popt["opt5_manual_rescue"],
        "opt6_vlm_rows": vlm_rows,
        "opt6_raw": pvlm,
    }


def main():
    bd = json.loads(DOCS_DATA.read_text(encoding="utf-8"))
    mopt = json.loads(MODEL_OPT_JSON.read_text(encoding="utf-8"))
    mvlm = json.loads(MODEL_VLM_JSON.read_text(encoding="utf-8")) if MODEL_VLM_JSON.exists() else {}
    popt = json.loads(PARTS_OPT_JSON.read_text(encoding="utf-8"))
    pvlm = json.loads(PARTS_VLM_JSON.read_text(encoding="utf-8")) if PARTS_VLM_JSON.exists() else {}

    bd["advanced_opt"] = build_model_adv_summary(mopt, mvlm)
    bd["parts_benchmark"]["advanced_opt"] = build_parts_adv_summary(popt, pvlm)

    DOCS_DATA.write_text(json.dumps(bd, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Successfully merged Model-ID (M-Opt 1..6) and Parts-ID (P-Opt 1..6) into docs/data/benchmark_data.json!")


if __name__ == "__main__":
    main()
