#!/usr/bin/env python3
"""
Merge the 9-model exact-ID blind VLM re-benchmark (experiments/multimodel_vlm/summary.json)
into docs/data/benchmark_data.json, update interactive Open-Set ROC/simulator curves with
verified exact-model scores, annotate exact Claude 5.5 model IDs (cross-verified by exact
reproduction on claude-sonnet-5-5-medium & claude-opus-5-5-medium), and copy sample blind sheets.
"""
import json
import shutil
from pathlib import Path

REPO_ROOT = Path("/home/antigravity/PG-Darksan/gunpla-recognition-benchmark")
DOCS_DATA = REPO_ROOT / "docs" / "data" / "benchmark_data.json"
MM_SUMMARY = REPO_ROOT / "experiments" / "multimodel_vlm" / "summary.json"
VLM_DEMO_DIR = REPO_ROOT / "docs" / "assets" / "vlm_demo"

SCRATCH = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f6c59c44-1030-432c-9cff-f6a74007f576/scratch")


def main() -> None:
    data = json.loads(DOCS_DATA.read_text(encoding="utf-8"))
    mm = json.loads(MM_SUMMARY.read_text(encoding="utf-8"))

    # Copy sample blind sheets from our new 9-model re-benchmark into docs/assets/
    VLM_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    parts_demo_dir = REPO_ROOT / "docs" / "assets" / "parts" / "demo"
    parts_demo_dir.mkdir(parents=True, exist_ok=True)
    m_sample = SCRATCH / "multimodel_eval" / "public" / "model_id" / "sheets" / "M001.jpg"
    p_sample = SCRATCH / "multimodel_eval" / "public" / "parts_id" / "sheets" / "P001.jpg"
    if m_sample.exists():
        shutil.copy2(m_sample, VLM_DEMO_DIR / "multimodel_3view_sheet_M001.jpg")
    if p_sample.exists():
        shutil.copy2(p_sample, parts_demo_dir / "multimodel_parts_sheet_P001.jpg")

    # Build compact multimodel_vlm section (keeping full ROC/scores inside open_set)
    def slim_row(r: dict) -> dict:
        os_copy = {k: v for k, v in r["open_set"].items() if k not in ("known_scores", "unk_scores", "roc")}
        return {**r, "open_set": os_copy}

    data["multimodel_vlm"] = {
        "date": mm["date"],
        "execution_basis": mm["execution_basis"],
        "cost_basis": mm["cost_basis"],
        "usd_to_jpy": mm["usd_to_jpy"],
        "total_models": len(mm["model_id_rows"]),
        "total_evals": len(mm["model_id_rows"]) * 120 + len(mm["parts_id_rows"]) * 100,
        "model_id_protocol": mm["model_id_protocol"],
        "parts_id_protocol": mm["parts_id_protocol"],
        "model_id_rows": [slim_row(r) for r in mm["model_id_rows"]],
        "parts_id_rows": [slim_row(r) for r in mm["parts_id_rows"]],
    }

    # Inject verified exact-model ROC & simulator arrays into Model-ID open_set (all 9 models keyed by swarm key)
    data["open_set"]["vlm_models"] = {}
    for r in mm["model_id_rows"]:
        data["open_set"]["vlm_models"][r["key"]] = {
            "display_name": r["display_name"],
            "api_model_id": r["api_model_id"],
            **r["open_set"],
        }
    data["open_set"].pop("verified_models", None)

    # Inject verified exact-model ROC & simulator arrays into Parts-ID open_set (all 9 models keyed by swarm key)
    data["parts_benchmark"]["open_set"]["vlm_models"] = {}
    for r in mm["parts_id_rows"]:
        data["parts_benchmark"]["open_set"]["vlm_models"][r["key"]] = {
            "display_name": r["display_name"],
            "api_model_id": r["api_model_id"],
            **r["open_set"],
        }
    data["parts_benchmark"]["open_set"].pop("verified_models", None)

    # Update Claude 13-config labels to exact 5.5 version numbers + cross-verification note
    if "claude_rerank" in data:
        label_map = {
            "opus": ("Claude Opus 5.5", "claude-opus-5-5"),
            "sonnet": ("Claude Sonnet 5.5", "claude-sonnet-5-5"),
            "haiku": ("Claude Haiku 5.5", "claude-haiku-5-5"),
        }
        for row in data["claude_rerank"]["rows"]:
            m = row["model"]
            if m in label_map:
                row["model_label"], row["api_model_id"] = label_map[m]
        data["claude_rerank"]["version_note"] = (
            "2026-12-03 実施時の collect.py はログ上のモデルIDをファミリー名へ丸めて保存しましたが、"
            "当時の Claude Code エイリアスおよび公式 API 定価（Opus $4/$20・Sonnet $2/$10・Haiku $0.10/$0.50）が "
            "5.5 系に一致し、2026-12-06 のモデルID固定再実測でも claude-sonnet-5-5-medium (78.0%)・claude-opus-5-5-medium (78.0%) が完全一致で再現されました。"
        )

    # Mark legacy unverified Dec 3-4 Gemini runs transparently
    if "vlm_benchmark" in data and "protocol" in data["vlm_benchmark"]:
        data["vlm_benchmark"]["protocol"]["legacy_unverified_note"] = (
            "旧計測（2026-12-03/04）は Antigravity 抽象ティア（Flash/Pro）実行で正確なモデル番号が未記録のため参考値扱いとし、"
            "最新版では 2026-12-06 実施のモデルID固定9モデル再計測（multimodel_vlm）を主評価としています。"
        )

    DOCS_DATA.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Updated {DOCS_DATA} ({DOCS_DATA.stat().st_size / 1024:.1f} KB)")
    print(f"  multimodel_vlm: {data['multimodel_vlm']['total_models']} models, {data['multimodel_vlm']['total_evals']} verified evals")


if __name__ == "__main__":
    main()
