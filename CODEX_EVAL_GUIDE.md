# 他PCの Codex（OpenAI GPT / Codex CLI 等）でブラインド検証＆レポート反映を行う手順書

本ガイドは、GitHub Pages で公開中のガンプラ画像特定技術検証レポート（全9モデル厳密比較・型番120問＋部品100問）と **100% 同一のブラインドコンタクトシート・同一採点ロジック** を使い、別PCで契約している Codex に処理させて結果をレポートへ反映するための手順書です。

---

## 1. 配布パック構成（GitHub Pages ログイン後にブラウザ内で復号DL）

| パック | 保存ZIP名 | 主な収録内容 |
|---|---|---|
| **Pack A（文面・全画像・スクリプト一式）** | `gunpla_codex_report_and_assets.zip` | 公開レポート全ソース（`docs/index.html`, `style.css`, `app.js`, `data/benchmark_data.json`）、`README.md`、`CODEX_EVAL_GUIDE.md`、レポート搭載**全552枚の画像アセット（`docs/assets/`）**、全9モデル生出力（`experiments/multimodel_vlm/`）、Claude 13構成生結果、ビルド・採点スクリプト一式（`scripts/`） |
| **Pack B（最新9モデル同一シート＋採点キット）** | `gunpla_codex_multimodel_sheets.zip` | **型番識別 3視点シート120枚（`blind_input/model_id/`）**、**部品識別 原寸ランナーシート100枚（`blind_input/parts_id/`）**、バッチJSON（各4分割・答えなし）、分離済み正解キー（`secret_keys/`）、ゼロ依存採点＆マージスクリプト（`score_codex_results.py`） |
| **既存 Pack 1（旧Pattern C 3種）** | `gunpla_pattern_c_sheets_ready.zip` | Step 7 Top-5 1視点シート 120枚×3種（生画像 / 赤輪郭線 / 減光背景）＋ Direct-100 一覧4枚 ＋ `run_gpt_eval.py` |
| **既存 Pack 2（元画像・マスク一式）** | `gunpla_base_images_and_masks.zip` | カタログ3視点 300枚 ＋ 評価100枚 ＋ 未登録20枚 ＋ 被写体マスクPNG 120枚 |
| **既存 Pack 3（前処理済み画像一式）** | `gunpla_preprocessed_contour_crop.zip` | BBoxクロップ ＋ 輪郭強調5パターン 全640枚 |

---

## 2. ゼロリーク（ブラインド評価）を守るための最重要ルール

> **重要**: `secret_keys/` ディレクトリには正解ラベルが含まれています。Codex にブラインド判定を行わせる際は、**`blind_input/` のみが見える作業ディレクトリ**（`secret_keys/` を一時的に外へ退避するか、参照禁止を明記）で実行してください。

---

## 3. Codex にそのまま渡せるブラインド判定プロンプト（バッチ実行用）

`Pack B` を展開し、`blind_input/` と出力先 `codex_results/` を用意したうえで、Codex に以下の指示を出してください（例：型番4バッチ × 30問、部品4バッチ × 25問）。

### A. 型番識別（Model-ID：120問 = 30問 × 4バッチ）
```text
あなたは厳密なブラインド画像判定ワーカーです。
`secret_keys/` や他の結果ファイルは一切読まないでください。

対象ファイル: `blind_input/model_id/batch_1.json`（同様に batch_2〜4 をそれぞれ独立に処理）
各エントリの `sheet` 画像（左: クエリ写真、右: 候補 A〜J の各3視点カタログ写真）を目視で丁寧に比較し、
候補一覧 `candidates` の中からクエリに最も一致する機体・グレードを判定してください。

判定ルール:
1. `best`: 最も近い候補のアルファベット1文字（A〜J）。カタログ外と思う場合も最も近い1文字を必ず出力。
2. `in_catalog`: クエリが候補リスト内のいずれかと同一製品（同一機体かつ同一グレード/バージョン）なら true、カタログ外の別機体・未登録バリエーションなら false。
3. `confidence`: 0.00〜1.00 の連続確信度（確実に一致=0.95前後、グレードに迷い=0.60〜0.80、カタログ外=0.05〜0.35）。

出力先: `codex_results/model_id/<MODEL_KEY>_b1.json`（b1〜b4）
JSON形式（厳守）:
{
  "model": "<MODEL_KEY>",
  "batch": 1,
  "elapsed_sec": <バッチ処理秒数>,
  "answers": {
    "M001": {"best": "A", "in_catalog": true, "confidence": 0.96},
    ...
  }
}
```

### B. 部品識別（Parts-ID：100問 = 25問 × 4バッチ）
```text
あなたは厳密なブラインド画像判定ワーカーです。
`secret_keys/` や他の結果ファイルは一切読まないでください。

対象ファイル: `blind_input/parts_id/batch_1.json`（同様に batch_2〜4 をそれぞれ独立に処理）
各エントリの `sheet` 画像（左: 切り離し済み単体部品クエリ、右: 候補 A〜E のランナー部品切り出し）を比較してください。
※クエリ部品は 0〜360° 任意に回転している場合があります。色・造形・ピン穴・モールド・肉抜き形状を基準に照合してください。

出力先: `codex_results/parts_id/<MODEL_KEY>_b1.json`（b1〜b4）
JSON形式（厳守）:
{
  "model": "<MODEL_KEY>",
  "batch": 1,
  "elapsed_sec": <バッチ処理秒数>,
  "answers": {
    "P001": {"best": "C", "in_catalog": true, "confidence": 0.94},
    ...
  }
}
```

---

## 4. 採点 ＆ レポートへの自動反映コマンド

### ステップ1：Pack B 単体でスコアを確認する（追加 pip 不要）
```bash
python3 score_codex_results.py \
  --model-key gpt-5.3-codex-medium \
  --display-name "GPT-5.3 Codex" \
  --api-id gpt-5.3-codex \
  --vendor OpenAI \
  --in-usd 1.75 --out-usd 14.0 \
  --keys-dir ./secret_keys \
  --model-preds ./codex_results/model_id \
  --parts-preds ./codex_results/parts_id
```

### ステップ2：Pack A（または git clone したリポジトリ）へ結果を反映してレポートを再ビルドする
```bash
# 1. 生出力と集計を experiments/multimodel_vlm/ に統合
python3 score_codex_results.py \
  --model-key gpt-5.3-codex-medium \
  --display-name "GPT-5.3 Codex" \
  --api-id gpt-5.3-codex \
  --vendor OpenAI \
  --in-usd 1.75 --out-usd 14.0 \
  --keys-dir ./secret_keys \
  --model-preds ./codex_results/model_id \
  --parts-preds ./codex_results/parts_id \
  --merge-repo /path/to/gunpla-recognition-benchmark

# 2. docs/data/benchmark_data.json へマージ＆適応型ハイブリッド解析を再計算
cd /path/to/gunpla-recognition-benchmark
python3 scripts/merge_multimodel_vlm.py
python3 scripts/compute_adaptive_analysis.py

# 3. スタンドアロンHTML ＆ GitHub Pages 用 AES-256-GCM 暗号化バンドルを再生成
python3 scripts/build_standalone_html.py dist/gunpla-recognition-unified-report.html
REPORT_PASSWORD='<共有パスワード>' python3 scripts/build_encrypted_site.py /path/to/gunpla-recognition-report
```
