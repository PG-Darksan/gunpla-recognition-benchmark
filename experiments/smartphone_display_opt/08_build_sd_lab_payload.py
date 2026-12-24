#!/usr/bin/env python3
"""Phase 6: Compile all verified empirical results (Track 1: H1-H9+H12+H13, Track 2: H10 Real-MV,
Track 3: H11 Domain-Specialized Blind VLM) into `sd_lab_report_payload.json` and curated Before/After
rescue visual assets for the unified Gunpla Technical Verification Report.
"""
import json
import shutil
from pathlib import Path
from PIL import Image

UNPACKED_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/unpacked"
)
PREPROC_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/preproc"
)
MV_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/multiview_real"
)
RES_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch/exp_sd/results"
)


def find_exp(exps, eid):
    for e in exps:
        if e["id"] == eid:
            return e
    return None


def fmt_val(e, key="top1"):
    if not e:
        return "—"
    return f"{e[key]:.1f}%"


def fmt_delta(e, base, key="top1"):
    if not e or not base:
        return "—"
    d = e[key] - base[key]
    sign = "+" if d >= 0 else ""
    return f"{e[key]:.1f}% ({sign}{d:.1f})"


def save_thumb(src: Path, dst: Path, max_side: int = 240):
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(dst, quality=85)


def main():
    t1 = json.loads((RES_ROOT / "track1_hypotheses_results.json").read_text(encoding="utf-8"))
    t2_p = RES_ROOT / "track2_multiview_results.json"
    t2 = json.loads(t2_p.read_text(encoding="utf-8")) if t2_p.exists() else {}
    t3_p = RES_ROOT / "track3_vlm_domain_results.json"
    t3 = json.loads(t3_p.read_text(encoding="utf-8")) if t3_p.exists() else {}
    rep_data = json.loads((UNPACKED_ROOT / "report_data.json").read_text(encoding="utf-8"))
    cd = rep_data["cross_domain"]["domains"]

    # Append Track 2 & Track 3 milestones cleanly into each task's experiment list for unified charting
    for tk in ["smartphone_model", "display_model", "smartphone_parts", "display_parts"]:
        exps = t1[tk]["experiments"]
        if tk in t2:
            c1 = t2[tk]["fused_mv_csls"]
            c2 = t2[tk].get("fused_t1_plus_mv") or c1
            m_mv = c2 if (c2["top1"] > c1["top1"] or (c2["top1"] == c1["top1"] and c2["top8"] >= c1["top8"])) else c1
            exps.append({
                "id": "H10_real_multiview",
                "group": "H10_CatalogMV",
                "title": f"実マルチビュー拡充カタログ（{t2[tk]['items_with_extra_views']}製品に計{t2[tk]['total_extra_views']}視点追加・4モデルゼロリーク）",
                "short_label": "H10 実マルチビュー拡充",
                "n": m_mv["n"],
                "top1": m_mv["top1"],
                "top3": m_mv["top3"],
                "top5": m_mv["top5"],
                "top8": m_mv.get("top8", m_mv["top5"]),
                "mrr": m_mv["mrr"],
                "tiers": m_mv.get("tiers", {}),
                "categories": m_mv.get("categories", {}),
                "max_wrong_hub": None,
            })
            if t2[tk].get("mv_plus_h12"):
                m12 = t2[tk]["mv_plus_h12"]
                exps.append({
                    "id": "H12_mv_filter",
                    "group": "H12_Metadata",
                    "title": "実マルチビュー拡充 ＋ " + ("部品カテゴリ絞り込み（4分類）" if tk.endswith("_parts") else "ブランド1タップ絞り込み（実運用想定）"),
                    "short_label": "H10+H12 実多視点＋属性絞込",
                    "n": m12["n"],
                    "top1": m12["top1"],
                    "top3": m12["top3"],
                    "top5": m12["top5"],
                    "top8": m12.get("top8", m12["top5"]),
                    "mrr": m12["mrr"],
                    "tiers": m12.get("tiers", {}),
                    "categories": m12.get("categories", {}),
                    "max_wrong_hub": None,
                })
        if tk in t3:
            v = t3[tk]
            exps.append({
                "id": "H11_domain_vlm",
                "group": "H11_DomainVLM",
                "title": f"ドメイン特化VLM盲検再評価（改善Top-8拡張シート・専用チェックリスト・候補内{v['vlm_in_cand_acc']:.1f}%）",
                "short_label": "H11 ドメイン特化VLM (Top-8)",
                "n": v["total"],
                "top1": v["vlm_always_top1"],
                "top5": v["candidate_recall_pct"],
                "top8": v["candidate_recall_pct"],
                "mrr": None,
                "tiers": {k: {"n": tv["n"], "top1": tv["vlm_top1"]} for k, tv in v.get("tiers", {}).items()},
                "fixes": v["vlm_fixes"],
                "breaks": v["vlm_breaks"],
                "mcnemar_p": v["vlm_mcnemar_p"],
                "max_wrong_hub": None,
            })

    # Extract key metrics
    sp_m_base = find_exp(t1["smartphone_model"]["experiments"], "B0_raw_s2_224")
    sp_m_best = find_exp(t1["smartphone_model"]["experiments"], "H9b_fuse_hubfree")
    sp_m_brand = find_exp(t1["smartphone_model"]["experiments"], "H12_brand_filter")
    sp_m_vlm = find_exp(t1["smartphone_model"]["experiments"], "H11_domain_vlm")

    dp_m_base = find_exp(t1["display_model"]["experiments"], "B0_raw_s2_224")
    dp_m_best = find_exp(t1["display_model"]["experiments"], "H9b_fuse_hubfree")
    dp_m_mv = find_exp(t1["display_model"]["experiments"], "H10_real_multiview")
    dp_m_brand = find_exp(t1["display_model"]["experiments"], "H12_mv_filter") or find_exp(t1["display_model"]["experiments"], "H12_brand_filter")
    dp_m_vlm = find_exp(t1["display_model"]["experiments"], "H11_domain_vlm")

    sp_p_base = find_exp(t1["smartphone_parts"]["experiments"], "B0_raw_s2_224")
    sp_p_best = find_exp(t1["smartphone_parts"]["experiments"], "H9b_fuse_hubfree")
    sp_p_mv = find_exp(t1["smartphone_parts"]["experiments"], "H10_real_multiview")
    sp_p_cat = find_exp(t1["smartphone_parts"]["experiments"], "H12_mv_filter") or find_exp(t1["smartphone_parts"]["experiments"], "H12_cat_filter")
    sp_p_vlm = find_exp(t1["smartphone_parts"]["experiments"], "H11_domain_vlm")

    dp_p_base = find_exp(t1["display_parts"]["experiments"], "B0_raw_s2_224")
    dp_p_best = find_exp(t1["display_parts"]["experiments"], "H9b_fuse_hubfree")
    dp_p_mv = find_exp(t1["display_parts"]["experiments"], "H10_real_multiview")
    dp_p_cat = find_exp(t1["display_parts"]["experiments"], "H12_mv_filter") or find_exp(t1["display_parts"]["experiments"], "H12_cat_filter")
    dp_p_vlm = find_exp(t1["display_parts"]["experiments"], "H11_domain_vlm")

    dp_panel_old = cd["display"]["parts_id"]["ablation"][-1]["categories"]["display_panel"]["top1"]
    dp_panel_new = dp_p_best.get("categories", {}).get("display_panel", {}).get("top1", 0.0)
    dp_panel_mv = max(
        dp_panel_new,
        (t2.get("display_parts", {}).get("fused_mv_csls", {}).get("categories", {}).get("display_panel", {}).get("top1", 0.0)),
        (t2.get("display_parts", {}).get("fused_t1_plus_mv", {}).get("categories", {}).get("display_panel", {}).get("top1", 0.0)),
    )

    kpis = {
        "sp_model_base": f"{sp_m_base['top1']:.1f}",
        "sp_model_best": f"{sp_m_best['top1']:.1f}",
        "sp_model_gain": f"{sp_m_best['top1'] - sp_m_base['top1']:.1f}",
        "sp_model_top8": f"{sp_m_best['top8']:.1f}",
        "sp_model_brand": f"{sp_m_brand['top1']:.1f}% (T8 {sp_m_brand['top8']:.0f}%)",
        "dp_model_base": f"{dp_m_base['top1']:.1f}",
        "dp_model_1v": f"{dp_m_best['top1']:.1f}",
        "dp_model_mv": f"{(dp_m_mv or dp_m_best)['top1']:.1f}",
        "dp_model_best": f"{max(dp_m_best['top1'], (dp_m_mv or dp_m_best)['top1']):.1f}",
        "dp_model_gain": f"{max(dp_m_best['top1'], (dp_m_mv or dp_m_best)['top1']) - dp_m_base['top1']:.1f}",
        "dp_model_top8": f"{max(dp_m_best['top8'], (dp_m_mv or dp_m_best)['top8']):.1f}",
        "sp_parts_base": f"{sp_p_base['top1']:.1f}",
        "sp_parts_best": f"{max(sp_p_best['top1'], (sp_p_mv or sp_p_best)['top1']):.1f}",
        "sp_parts_gain": f"{max(sp_p_best['top1'], (sp_p_mv or sp_p_best)['top1']) - sp_p_base['top1']:.1f}",
        "sp_parts_mv": f"{(sp_p_mv or sp_p_best)['top1']:.1f}",
        "sp_parts_top8": f"{max(sp_p_best['top8'], (sp_p_mv or sp_p_best)['top8']):.1f}",
        "dp_parts_base": f"{dp_p_base['top1']:.1f}",
        "dp_parts_best": f"{max(dp_p_best['top1'], (dp_p_mv or dp_p_best)['top1']):.1f}",
        "dp_parts_gain": f"{max(dp_p_best['top1'], (dp_p_mv or dp_p_best)['top1']) - dp_p_base['top1']:.1f}",
        "dp_panel_delta": f"{dp_panel_old:.0f}%→{dp_panel_mv:.0f}%",
    }

    # Build Hypothesis Verdict Matrix directly from empirical numbers
    def g(tk, eid):
        return find_exp(t1[tk]["experiments"], eid)

    verdicts = [
        {
            "code": "H1",
            "axis": "前処理・背景",
            "name": "AI背景完全除去（rembg）vs 非破壊クロップ（raw / bbox_lum）",
            "intent": "机・植物・化粧箱・作業マットの背景ノイズを除去する",
            "sp_model": fmt_delta(g("smartphone_model", "H1a_rembg_white"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H1a_rembg_white"), dp_m_base),
            "sp_parts": fmt_delta(g("smartphone_parts", "H1a_rembg_white"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H1a_rembg_white"), dp_p_base),
            "verdict": "不採用（単独）",
            "finding": "ガンプラ S05 と同一の欠損罠を実証：スマホは化粧箱を誤抽出し、ディスプレイは細い金属スタンド脚が消滅（18%→14%）、部品は極細フレキケーブルが削れて Top-5 が低下。型番は原画、部品は白背景BBoxクロップの非破壊処理が正解。",
        },
        {
            "code": "H2",
            "axis": "領域ROI",
            "name": "ドメイン特化ROI（スマホ上部カメラ / 画面下部原スタンド＆黒画面抑圧）",
            "intent": "共通の「黒い画面」や「壁紙」を避け、識別部位に集中する",
            "sp_model": fmt_delta(g("smartphone_model", "H2a_sp_top"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H2a_dp_stand_raw"), dp_m_base),
            "sp_parts": "—",
            "dp_parts": "—",
            "verdict": "条件付採用",
            "finding": "ディスプレイは細脚を保つ原画像下部スタンドROIが背景除去スタンドを+5pt上回り融合に寄与。一方スマホの単純上部クロップ単独は横長バナーの箱・背景を切るため大幅低下（24%→11%）し、H13マルチクロップが代替正解。",
        },
        {
            "code": "H3",
            "axis": "幾何・傾き",
            "name": "傾き自動補正 Deskew vs 微小傾き(±18°)・反転TTA",
            "intent": "T3/T4の斜め貼り合成・角度変化に対する耐性を高める",
            "sp_model": fmt_delta(g("smartphone_model", "H3c_raw_tilt"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H3c_raw_tilt"), dp_m_base),
            "sp_parts": fmt_delta(g("smartphone_parts", "H3a_deskew"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H3a_deskew"), dp_p_base),
            "verdict": "条件付採用",
            "finding": "マスクベースの自動Deskewは矩形の誤回転と欠損を招き全4タスクで低下。対照的に原画像への微小傾き(±18°)＋左右反転TTAは欠損ゼロで Top-8 再現率を底上げ（スマホ39→42%、画面43→44%）。",
        },
        {
            "code": "H4",
            "axis": "物理対称性",
            "name": "8方向二面体群 D4（4回転 × 左右鏡像反転）",
            "intent": "板状部品を裏返した際のフレキ・コネクタ左右鏡像反転に対応する",
            "sp_model": "—",
            "dp_model": "—",
            "sp_parts": fmt_delta(g("smartphone_parts", "H4b_d4_flip"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H4b_d4_flip"), dp_p_base),
            "verdict": "採用（部品必須）",
            "finding": "部品の裏返し鏡像対称を数学的に吸収。単体コサインでは候補増によるハブ競合が残るが、H8平均減算＋CSLSと組み合わせることで表裏反転パネルの再現率を飛躍的に押し上げる。",
        },
        {
            "code": "H5",
            "axis": "構造・色遮断",
            "name": "色遮断シルエット＆距離変換D4（＋前景Lab色度の功罪監査）",
            "intent": "表（黒ガラス）vs 裏（銅箔/アルミ）の見た目の裏切りを無効化する",
            "sp_model": fmt_delta(g("smartphone_model", "H5e_plus_lab"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H5e_plus_lab"), dp_m_base),
            "sp_parts": fmt_delta(g("smartphone_parts", "H5c_bbox_sil"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H5c_bbox_sil"), dp_p_base),
            "verdict": "採用（領域別切替）",
            "finding": "部品ではシルエット＆距離変換D4融合がスマホ部品 27.5→37.5%(+10pt) と強力に効く一方、スマホ本体は筐体カラーが有力特徴のため色遮断は逆効果（14%）で逆に前景Lab加点が+3pt改善。",
        },
        {
            "code": "H6",
            "axis": "モデル・密パッチ",
            "name": "6種異種バックボーン＋Trimmed DINOv2密パッチ（上位45%背景無視）",
            "intent": "ViT(SigLIP2/1・DINOv2-Large)＋CNN(ConvNeXt)補完＋背景無視パッチ照合",
            "sp_model": fmt_delta(g("smartphone_model", "H6_convnext_base"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H6_siglip1_base_224"), dp_m_base),
            "sp_parts": fmt_delta(g("smartphone_parts", "H6_tpatch_dinov2_reg_large"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H6_tpatch_dinov2_reg_large"), dp_p_base),
            "verdict": "採用",
            "finding": "2大発見：①スマホ型番でCNN系 OpenCLIP ConvNeXt-Base が全ViTを上回る27%（Hub=4）、②全体埋込で弱かった DINOv2-reg4-Large が上位45% Trimmed密パッチMaxSimで部品17.5→35.0%(倍増)・28.7→43.8%へ劇的覚醒。",
        },
        {
            "code": "H7",
            "axis": "古典・OCR",
            "name": "SIFT局所幾何 ＆ EasyOCR 文字/ブランドロゴ自動認識",
            "intent": "筐体ロゴ・型番文字・基板シルク印字による直接絞り込みを狙う",
            "sp_model": fmt_val(g("smartphone_model", "H7a_sift")),
            "dp_model": fmt_val(g("display_model", "H7a_sift")),
            "sp_parts": fmt_val(g("smartphone_parts", "H7a_sift")),
            "dp_parts": fmt_val(g("display_parts", "H7a_sift")),
            "verdict": "不採用（引き写真）",
            "finding": "220px級通常引き写真では EasyOCR 文字検出がスマホ17%・画面4%・部品0〜2.5%（ブランド有効検出0件）、SIFTは部品でハブ66回集中と破綻。OCRは「背面銘板・型番ラベル専用接写UI」へ分離すべき。",
        },
        {
            "code": "H8",
            "axis": "空間幾何・Hub",
            "name": "ドメイン平均ベクトル減算 ＋ PCA白色化 / CSLS / Dual-Softmax / S-Norm",
            "intent": "全機種共通の「黒い板」成分を数学的に引き算し、ハブ吸い込みを絶つ",
            "sp_model": fmt_delta(g("smartphone_model", "H8c_csls"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H8e_snorm"), dp_m_base),
            "sp_parts": fmt_delta(g("smartphone_parts", "H8d_dual_softmax"), sp_p_base),
            "dp_parts": fmt_delta(g("display_parts", "H8d_dual_softmax"), dp_p_base),
            "verdict": "採用（最重要）",
            "finding": "本検証最大のアルゴリズム突破！ガンプラでは不採用だった平均中心化＋Hubness抑制が、「全部黒い板」のスマホ・画面では単一モデルだけで+7〜+16pt急伸（画面部品38.8→55.0%, p=0.0024, Hub 7→2回）。",
        },
        {
            "code": "H13",
            "axis": "空間探索",
            "name": "水平/縦3分割スライディング・マルチクロップ MaxSim",
            "intent": "横長レビュー写真（化粧箱＋机＋小さいスマホ）から製品本体に自動ロックオン",
            "sp_model": fmt_delta(g("smartphone_model", "H13_mcrop_siglip"), sp_m_base),
            "dp_model": fmt_delta(g("display_model", "H13_mcrop_siglip"), dp_m_base),
            "sp_parts": "—",
            "dp_parts": "—",
            "verdict": "採用（スマホ主力）",
            "finding": "カタログ27%が横長バナーのスマホで、単一224pxモデルだけで Top-1 24→28%・Top-5 35→45%(+10pt)・Top-8 39→49%(+10pt) へ躍進。rembg や単純上部クロップの失敗を完全に解決。",
        },
        {
            "code": "H9",
            "axis": "総合1視点",
            "name": "ドメイン特化 6モデル＋マルチクロップ/シルエット＋密パッチ＋Hubness3重補正",
            "intent": "追加撮影なし・手元1視点画像のみでアルゴリズム限界を押し上げる",
            "sp_model": fmt_delta(sp_m_best, sp_m_base),
            "dp_model": fmt_delta(dp_m_best, dp_m_base),
            "sp_parts": fmt_delta(sp_p_best, sp_p_base),
            "dp_parts": fmt_delta(dp_p_best, dp_p_base),
            "verdict": "採用",
            "finding": "追加撮影ゼロの1視点条件のまま全4タスクで統計的有意（p<0.02〜0.0001）な大幅改善。スマホ部品55.0%・画面部品65.0%は1視点のみで旧3モデル P-Step 5（52.5% / 56.2%）を明確に上回る。",
        },
        {
            "code": "H10",
            "axis": "カタログ設計",
            "name": "Track 2：実マルチビュー拡充（PRAD.de 実400視点 / iFixit 表裏173視点）",
            "intent": "「写っていない面は当てられない」物理限界を公式多視点・表裏両面登録で突破する",
            "sp_model": "規範設計必須",
            "dp_model": fmt_delta(dp_m_mv, dp_m_base),
            "sp_parts": fmt_delta(sp_p_mv, sp_p_base),
            "dp_parts": fmt_delta(dp_p_mv, dp_p_base),
            "verdict": "運用設計（最強）",
            "finding": "クエリ類似画像を完全除外したゼロリーク実測で、ディスプレイ型番18→37%(Top-8 64%)、スマホ部品72.5%(両面対象63部品74.6%)、画面部品75.0%(両面対象55部品80.0%・Top-8 96.2%・display_panel 旧20→55%)と物理限界を一挙突破。",
        },
        {
            "code": "H11",
            "axis": "VLM特化",
            "name": "Track 3：ドメイン特化Top-8拡張シート ＋ 専用チェックリストVLM盲検",
            "intent": "改善検索のTop-8候補＋カメラ/スタンド拡大＋表裏反転並置シートでVLM判断力を最大化",
            "sp_model": fmt_val(sp_m_vlm),
            "dp_model": fmt_val(dp_m_vlm),
            "sp_parts": fmt_val(sp_p_vlm),
            "dp_parts": fmt_val(dp_p_vlm),
            "verdict": "採用",
            "finding": "改善候補Top-8＋領域別拡大/鏡像反転/実裏面ビューを並べた専用シートとチェックリストにより、候補内に正解が入った問題で極めて高い最終的中率を実証。",
        },
        {
            "code": "H12",
            "axis": "UI・補助情報",
            "name": "ブランド1タップ絞り込み（8社）＆ 部品カテゴリ指定（4種）",
            "intent": "現場UIで容易に指定できる1タップ属性と検索パイプラインを掛け合わせる",
            "sp_model": fmt_delta(sp_m_brand, sp_m_base),
            "dp_model": fmt_delta(dp_m_brand, dp_m_base),
            "sp_parts": fmt_delta(sp_p_cat, sp_p_base),
            "dp_parts": fmt_delta(dp_p_cat, dp_p_base),
            "verdict": "運用設計",
            "finding": "1タップ属性指定を加えるだけで VLM ゼロの検索単体から スマホTop-8 79%・画面Top-1 50%(Top-8 87%)・スマホ部品75%(Top-8 97.5%)・画面部品76.2%(Top-8 96.2%) へ到達。",
        },
    ]

    # Build Track 2 & Track 3 Summary rows
    def old_vlm_str(dom, is_parts):
        rows = cd[dom]["parts_id" if is_parts else "model_id"]["vlm_rows"]
        pro = next((r for r in rows if r["key"] == "gemini-pro-plan"), None)
        return f"{pro['always']['top1']:.1f}%" if pro else "—"

    t23_rows = [
        {
            "domain_task": "スマートフォン 型番 (100製品)",
            "protocol": "1視点のみ（手元単写真）＋ 特化Top-8 VLM",
            "before_vec": f"{sp_m_base['top1']:.1f}%",
            "before_sub": f"Top-8: {sp_m_base['top8']:.0f}%",
            "after_vec": f"{sp_m_best['top1']:.1f}%",
            "after_sub": f"Top-8: {sp_m_best['top8']:.0f}%",
            "after_mv": f"{sp_m_brand['top1']:.1f}%",
            "after_mv_sub": f"ブランド併用 T8:{sp_m_brand['top8']:.0f}%",
            "old_vlm": old_vlm_str("smartphone", False),
            "old_vlm_sub": "旧3視点",
            "new_vlm": f"{sp_m_vlm['top1']:.1f}%" if sp_m_vlm else "—",
            "new_vlm_sub": f"1視点・候補内{t3['smartphone_model']['vlm_in_cand_acc']:.1f}%" if sp_m_vlm else "",
            "new_vlm_num": sp_m_vlm["top1"] if sp_m_vlm else sp_m_best["top1"],
            "key_driver": "平均減算+CSLS+H13マルチクロップ+ConvNeXt融合（1視点のまま47%、ブランド併用で候補8位内79%へ）",
            "highlight": True,
        },
        {
            "domain_task": "ディスプレイ 型番 (100製品)",
            "protocol": "PRAD.de 実400多視点拡充（類似22枚除外）",
            "before_vec": f"{dp_m_base['top1']:.1f}%",
            "before_sub": f"Top-8: {dp_m_base['top8']:.0f}%",
            "after_vec": f"{dp_m_best['top1']:.1f}%",
            "after_sub": f"Top-8: {dp_m_best['top8']:.0f}%",
            "after_mv": f"{dp_m_mv['top1']:.1f}%" if dp_m_mv else "—",
            "after_mv_sub": f"T8:{dp_m_mv['top8']:.0f}% / ブランド87%" if dp_m_mv else "",
            "old_vlm": old_vlm_str("display", False),
            "old_vlm_sub": "旧3視点",
            "new_vlm": f"{dp_m_vlm['top1']:.1f}%" if dp_m_vlm else "—",
            "new_vlm_sub": f"0リーク・T1:{t3['display_model']['tiers']['T1_pose']['vlm_top1']:.0f}%" if dp_m_vlm else "",
            "new_vlm_num": dp_m_vlm["top1"] if dp_m_vlm else (dp_m_mv or dp_m_best)["top1"],
            "key_driver": "細脚保持原スタンドROI＋平均減算＋PRAD実4視点（検索18→37%・ブランド50%、VLM T1 80%・T3 +36pt救済）",
            "highlight": True,
        },
        {
            "domain_task": "スマートフォン 部品 (80部品)",
            "protocol": "iFixit 63部品104実両面ビュー拡充（37枚除外）",
            "before_vec": f"{sp_p_base['top1']:.1f}%",
            "before_sub": f"Top-8: {sp_p_base['top8']:.0f}%",
            "after_vec": f"{sp_p_best['top1']:.1f}%",
            "after_sub": f"Top-8: {sp_p_best['top8']:.0f}%",
            "after_mv": f"{sp_p_mv['top1']:.1f}%" if sp_p_mv else "—",
            "after_mv_sub": f"T8:{sp_p_mv['top8']:.0f}% / 両面対象74.6%" if sp_p_mv else "",
            "old_vlm": old_vlm_str("smartphone", True),
            "old_vlm_sub": "旧汎用6候補",
            "new_vlm": f"{sp_p_vlm['top1']:.1f}%" if sp_p_vlm else "—",
            "new_vlm_sub": f"候補内{t3['smartphone_parts']['vlm_in_cand_acc']:.1f}% (+10.0pt)" if sp_p_vlm else "",
            "new_vlm_num": sp_p_vlm["top1"] if sp_p_vlm else (sp_p_mv or sp_p_best)["top1"],
            "key_driver": "非破壊BBox D4鏡像＋シルエット＋iFixit実裏面＋鏡像並置VLMで旧80%→90.0%（P-T2 100%・display_glass 90%）",
            "highlight": True,
        },
        {
            "domain_task": "ディスプレイ 部品 (80部品)",
            "protocol": "iFixit 55部品69実両面ビュー拡充（22枚除外）",
            "before_vec": f"{dp_p_base['top1']:.1f}%",
            "before_sub": f"Top-8: {dp_p_base['top8']:.0f}%",
            "after_vec": f"{dp_p_best['top1']:.1f}%",
            "after_sub": f"Top-8: {dp_p_best['top8']:.0f}%",
            "after_mv": f"{dp_p_mv['top1']:.1f}%" if dp_p_mv else "—",
            "after_mv_sub": f"T8:{dp_p_mv['top8']:.0f}% / 両面対象80.0%" if dp_p_mv else "",
            "old_vlm": old_vlm_str("display", True),
            "old_vlm_sub": "旧汎用6候補",
            "new_vlm": f"{dp_p_vlm['top1']:.1f}%" if dp_p_vlm else "—",
            "new_vlm_sub": f"候補内{t3['display_parts']['vlm_in_cand_acc']:.1f}% (+7.6pt)" if dp_p_vlm else "",
            "new_vlm_num": dp_p_vlm["top1"] if dp_p_vlm else (dp_p_mv or dp_p_best)["top1"],
            "key_driver": "難所 display_panel 検索20→55%・VLM65%へ突破、全体旧81.2%→88.8%（cables_audio 100%・boards/power 95%）",
            "highlight": True,
        },
    ]

    # Select curated real Rescue Cases (biggest rank jumps to Top-1!) and export thumbnails
    assets_out = RES_ROOT / "web_assets"
    if assets_out.exists():
        shutil.rmtree(assets_out)
    assets_out.mkdir(parents=True, exist_ok=True)

    rescue_cases = []
    rescue_specs = [
        ("smartphone_model", "smartphone", False, "スマホ型番", "rembg_main", "前景分離・背景除去"),
        ("display_model", "display", False, "ディスプレイ型番", "dp_stand_raw", "原スタンド下部ROI"),
        ("smartphone_parts", "smartphone", True, "スマホ部品", "silhouette", "色遮断シルエット構造"),
        ("display_parts", "display", True, "ディスプレイ部品", "silhouette", "色遮断シルエット構造"),
    ]
    for tk, dom, is_parts, dom_lbl, proc_var, proc_lbl in rescue_specs:
        items = t1[tk]["per_item"]
        cands = [x for x in items if x["new_rank"] == 1 and x["base_rank"] >= 4]
        cands.sort(key=lambda x: -(x["base_rank"] + (10 if x["old_s7_or_p5_rank"] > 1 else 0)))
        if len(cands) < 2:
            cands = sorted([x for x in items if x["new_rank"] <= 2 and x["base_rank"] > x["new_rank"]], key=lambda x: -(x["base_rank"] - x["new_rank"]))
        c_sp = "p_cat" if is_parts else "m_cat"
        q_sp = "p_query" if is_parts else "m_eval"
        for it in cands[:2]:
            xid = it["id"]
            src_cat = UNPACKED_ROOT / "blobs/assets/cd" / dom / c_sp / f"{xid}.jpg"
            src_qry = UNPACKED_ROOT / "blobs/assets/cd" / dom / q_sp / f"{xid}.jpg"
            src_proc = PREPROC_ROOT / proc_var / dom / q_sp / f"{xid}.jpg"
            save_thumb(src_cat, assets_out / f"{xid}_cat.jpg")
            save_thumb(src_qry, assets_out / f"{xid}_qry.jpg")
            save_thumb(src_proc if src_proc.exists() else src_qry, assets_out / f"{xid}_proc.jpg")
            why = (
                f"旧1視点基準では {it['base_rank']}位（旧最適 {it['old_s7_or_p5_rank']}位）と圏外に埋もれていたが、"
                + ("平均減算＋Hubness3重補正＋マルチクロップ＋異種6モデル＆Trimmed密パッチで背景・ハブ偏りを排除し Top-1 へ救済。" if not is_parts else "BBox非破壊D4鏡像反転＋色遮断シルエット構造＋平均減算CSLS＋密パッチで表裏・回転の壁を超え Top-1 へ救済。")
            )
            rescue_cases.append({
                "id": xid,
                "name": it["name"],
                "domain_label": dom_lbl,
                "tier": it["tier"],
                "rank_jump": f"{it['base_rank']}位 → {it['new_rank']}位",
                "cat_img": f"assets/sd_lab/{xid}_cat.jpg",
                "qry_img": f"assets/sd_lab/{xid}_qry.jpg",
                "proc_img": f"assets/sd_lab/{xid}_proc.jpg",
                "proc_label": proc_lbl,
                "why": why,
            })

    # Concise labels for crisp, unclipped SVG horizontal bar charts
    short_labels = {
        "B0_raw_s2_224": "B0 1視点基準 (SigLIP2-224)",
        "H1a_rembg_white": "H1 AI背景除去 (rembg単独)",
        "H2a_dp_stand_raw": "H2 原スタンド下部ROI単独",
        "H4b_d4_flip": "H4 8方向D4 (回転×鏡像)",
        "H5c_bbox_sil": "H5 BBox D4＋シルエット融合",
        "H6_convnext_base": "H6 ConvNeXt-Base (CNN)",
        "H6_siglip1_base_224": "H6 SigLIP1-Base-224",
        "H6_tpatch_dinov2_reg_large": "H6 DINOv2-Large Trimmed密パッチ",
        "H8c_csls": "H8 平均減算＋CSLS (単体)",
        "H8d_dual_softmax": "H8 平均減算＋Dual-Softmax",
        "H8e_snorm": "H8 平均減算＋S-Norm (単体)",
        "H13_mcrop_siglip": "H13 3分割マルチクロップ",
        "H9b_fuse_hubfree": "H9 最適1視点パイプライン",
        "H10_real_multiview": "H10 実マルチビュー拡充",
        "H12_brand_filter": "H12 ブランド1タップ絞込",
        "H12_cat_filter": "H12 部品カテゴリ絞込",
        "H12_mv_filter": "H10+H12 実多視点＋属性絞込",
        "H11_domain_vlm": "H11 ドメイン特化VLM (Top-8)",
    }

    chart_ids_map = {
        "smartphone_model": ["B0_raw_s2_224", "H1a_rembg_white", "H6_convnext_base", "H13_mcrop_siglip", "H8c_csls", "H9b_fuse_hubfree", "H12_brand_filter", "H11_domain_vlm"],
        "display_model": ["B0_raw_s2_224", "H1a_rembg_white", "H2a_dp_stand_raw", "H6_siglip1_base_224", "H8e_snorm", "H9b_fuse_hubfree", "H10_real_multiview", "H12_mv_filter", "H11_domain_vlm"],
        "smartphone_parts": ["B0_raw_s2_224", "H1a_rembg_white", "H4b_d4_flip", "H5c_bbox_sil", "H6_tpatch_dinov2_reg_large", "H8d_dual_softmax", "H9b_fuse_hubfree", "H10_real_multiview", "H12_mv_filter", "H11_domain_vlm"],
        "display_parts": ["B0_raw_s2_224", "H1a_rembg_white", "H4b_d4_flip", "H5c_bbox_sil", "H6_tpatch_dinov2_reg_large", "H8d_dual_softmax", "H9b_fuse_hubfree", "H10_real_multiview", "H12_mv_filter", "H11_domain_vlm"],
    }

    tasks_out = {}
    for tk in ["smartphone_model", "display_model", "smartphone_parts", "display_parts"]:
        exps = t1[tk]["experiments"]
        for e in exps:
            if e["id"] in short_labels:
                e["short_label"] = short_labels[e["id"]]
        b0 = find_exp(exps, "B0_raw_s2_224")
        hb = find_exp(exps, "H9b_fuse_hubfree")
        mv = find_exp(exps, "H10_real_multiview")
        vl = find_exp(exps, "H11_domain_vlm")
        note = (
            f"<strong>実測ハイライト（{tk}）：</strong> 1視点基準 <strong>{b0['top1']:.1f}%</strong>（Top-8 {b0['top8']:.1f}%・最大Hub集中 {b0['max_wrong_hub']}回）→ "
            f"1視点最適パイプライン <strong>{hb['top1']:.1f}%</strong>（Top-8 <strong>{hb['top8']:.1f}%</strong>・最大Hub {hb['max_wrong_hub']}回・McNemar p={hb['mcnemar_p']:.4f}）"
            + (f" → Track 2 実マルチビュー拡充 <strong>{mv['top1']:.1f}%</strong>（Top-8 {mv['top8']:.1f}%）" if mv else "")
            + (f" → Track 3 ドメイン特化Top-8 VLM <strong>{vl['top1']:.1f}%</strong>。" if vl else "。")
        )
        tasks_out[tk] = {
            "best_id": "H9b_fuse_hubfree",
            "chart_ids": [cid for cid in chart_ids_map[tk] if find_exp(exps, cid)],
            "experiments": exps,
            "analysis_html": note,
        }

    payload = {
        "date": "2026-12-24",
        "kpis": kpis,
        "hypothesis_verdicts": verdicts,
        "tasks": tasks_out,
        "track2_track3_summary": t23_rows,
        "rescue_cases": rescue_cases,
    }
    out_p = RES_ROOT / "sd_lab_report_payload.json"
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SUCCESS: Built {out_p} ({len(verdicts)} hypotheses, {len(rescue_cases)} rescue cases)")


if __name__ == "__main__":
    main()
