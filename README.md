# ガンプラ画像特定Webアプリ 統合技術検証レポート（9モデル厳密比較・型番100製品 ／ 部品80部品）

ガンプラ等の製品カタログおよび分解部品表を登録し、撮影画像から**製品型番**および**微細単体部品**を特定する Web アプリケーション（Visual Product & Parts Retrieval）について、実測データに基づき設計指針を1つのリポジトリ・1つの資料に統合した技術検証リポジトリです。

2026年12月6日に**モデル番号が未記録だった旧 Gemini 検証を廃止し、プラン容量（Swarm モデル固定ワーカー）で全9モデルを同一ブラインド条件で完全再計測（計1,980件）**しました。費用は **2026年12月時点の Google AI Studio / Anthropic 公式API定価（`$1 = ¥150`）**で算出しています。

レポート本体は縦長化を防ぐため **3大タブ × サブタブ構成** へ再編しています：
1. **総合比較・API費用**（① 9モデル横断比較・推奨構成 ／ ② 適応型ハイブリッド〔Step 7×LLM〕 ／ ③ 公式API単価・算出根拠・モデル監査 ／ ④ 文面・画像DL〔Codex連携〕）
2. **型番識別（完成品 100製品）**（① 概要・データ ／ ② 埋め込み・8段改善 ／ ③ 9モデルVLM・Claude比較 ／ ④ 最適化・エラー・未知検知 ／ ⑤ 全100件・実装設計）
3. **部品識別（部品表 80部品）**（① 概要・部品表形式 ／ ② 埋め込み・6段改善・P-Opt ／ ③ 9モデルVLM実測比較 ／ ④ エラー・未知検知 ／ ⑤ 全80部品・実装設計）

---

## 統合資料の閲覧・暗号化ビルド構成

本リポジトリ（`gunpla-recognition-benchmark` / Public）に、全検証コード・生結果・平文Web資料・1ファイル完結HTML・AES-256-GCM暗号化バンドルを一元管理しています。

- **公開Webレポート（GitHub Pages）**: https://pg-darksan.github.io/gunpla-recognition-benchmark/
- **動画：PDFカタログの写真と型番を結ぶモデルの記録（2026-12-29）**: https://pg-darksan.github.io/gunpla-recognition-benchmark/pdf-linker/
- **続き：写真と型番を結ぶモデルを、V1からV3まで育てた記録（最終試験 V3 77.7%・Haiku 5.5 99.3%、容量17MB）**: https://pg-darksan.github.io/gunpla-recognition-benchmark/pdf-linker-gpu/
- **カタログ写真は何枚、どの角度から撮れば足りるか（2026-12-30、`experiments/catalog_angle_2026-12-30/`）**: https://pg-darksan.github.io/gunpla-recognition-benchmark/catalog-angle/
- **① 平文インタラクティブWeb資料（ソース）**: [`docs/index.html`](./docs/index.html)
- **② 1ファイル完結スタンドアロンHTML**: [`dist/gunpla-recognition-unified-report.html`](./dist/gunpla-recognition-unified-report.html)（全画像・データ埋め込み済み）
  ```bash
  python3 scripts/build_standalone_html.py dist/gunpla-recognition-unified-report.html
  ```
- **③ AES-256-GCM 暗号化公開バンドル**: [`dist/encrypted-report/`](./dist/encrypted-report/)（Web Crypto API `PBKDF2-HMAC-SHA256` 600,000回反復 ＋ `AES-256-GCM` により単一バイナリ `payload.enc` に暗号化。*※閲覧パスワード自体はリポジトリに保存しません*）
  ```bash
  REPORT_PASSWORD='<共有パスワード>' python3 scripts/build_encrypted_site.py dist/encrypted-report
  ```
- *(参考)* Cloudflare Pages ＋ Cloudflare Access（Zero Trust）構成ガイドも [`CLOUDFLARE_ACCESS_SETUP.md`](./CLOUDFLARE_ACCESS_SETUP.md) に同梱しています。

---

## 全9モデル 厳密ブラインド再計測結果（2026-12-06・計1,980件）

- **実行環境**: Antigravity プラン容量（Swarm モデル固定ワーカー・推論設定明記）
- **費用算出**: 2026年12月6日時点 公式API単価（入力＋推論込み出力・`$1 = ¥150`）。※`gemini-3.8-flash` は 2026年12月31日まで半額（`$0.75/$3.75`）、2027年1月1日より標準定価（`$1.50/$7.50`）へ改定予定。
- **候補ベースライン**: 型番識別 = Step 7 ベクトル単体 **86.0%**（候補再現率 96.0%・未知 AUROC 0.723・条件発動率 40.0%）、部品識別 = P-Step 5 ベクトル単体 **80.0%**（候補再現率 90.0%・未知 AUROC 0.855・条件発動率 41.2%）。

| モデル名（公式API ID） | API定価 (`$/1M in/out`) | 型番 単体 / 条件40% / 別機体 | 型番 未知AUC (棄却/20) | 部品 単体 / 条件41% (候補内) | 部品 未知AUC (棄却/20) | 実測速度 (型番/部品) | 条件付API費用/1k (型番 / 部品) |
|---|---:|---|---:|---|---:|---:|---:|
| **Gemini 4 Carbon** (`gemini-4-carbon`) | `$4.00 / $20.00` | **87.0%** / **90.0%** / **90.0%** | **0.981 (20/20)** | **87.5%** / **87.5%** (**97.2%**) | 0.946 (**20/20**) | 27.9s / 28.8s | ¥984 / ¥879 |
| **Gemini 4 Neon** (`gemini-4-neon`) | `$3.00 / $15.00` | 85.0% / 88.0% / **90.0%** | 0.970 (18/20) | 86.2% / 86.2% (95.8%) | **0.968 (20/20)** | 8.8s / 7.3s | **¥648 / ¥566** |
| **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) | `$1.50 / $7.50` | 83.0% / 85.0% / **88.0%** | 0.896 (17/20) | 85.0% / 85.0% (94.4%) | 0.927 (17/20) | **4.4s / 3.8s** | **¥279 / ¥237** |
| **Gemini 3.8 Flash** (`gemini-3.8-flash`) | `$0.75 / $3.75` *(2027〜 `$1.50/$7.50`)* | 83.0% / 88.0% / 87.0% | 0.861 (16/20) | 83.8% / 85.0% (93.1%) | 0.816 (15/20) | 8.1s / 7.3s | ¥144 / ¥124 *(2027〜 ¥288/¥249)* |
| **Claude Sonnet 5.5** (`claude-sonnet-5-5`) | `$2.00 / $10.00` | 78.0% / 83.0% / 86.0% | 0.905 (15/20) | 81.2% / 83.8% (90.3%) | 0.875 (15/20) | 3.0s / 2.7s | ¥306 / ¥241 |
| **Claude Opus 5.5** (`claude-opus-5-5`) | `$4.00 / $20.00` | 78.0% / 82.0% / 85.0% | 0.938 (16/20) | 77.5% / 80.0% (86.1%) | 0.921 (17/20) | 3.9s / 3.6s | ¥624 / ¥495 |
| Gemini 3 Flash (`gemini-3-flash-preview`) | `$0.50 / $3.00` | 67.0% / 82.0% / 79.0% | 0.699 (10/20) | 63.7% / 77.5% (70.8%) | 0.854 (13/20) | 2.8s / 2.1s | ¥97 / ¥84 *(精度劣化)* |
| Gemini 3.5 Flash-Lite (`gemini-3.5-flash-lite`) | `$0.30 / $2.50` | 62.0% / 79.0% / 80.0% | 0.869 (15/20) | 70.0% / 78.8% (77.8%) | 0.743 (7/20) | 1.8s / 2.1s | ¥50 / ¥42 *(精度劣化)* |
| Gemini 2.5 Flash (`gemini-2.5-flash`) | `$0.30 / $2.50` | 53.0% / 75.0% / 73.0% | 0.685 (9/20) | 71.2% / 78.8% (79.2%) | 0.732 (11/20) | 2.1s / 2.2s | ¥62 / ¥55 *(精度劣化)* |

### 主要な設計指針
1. **明確な世代の壁（実用下限 = `gemini-3.8-flash`）**: `gemini-2.5-flash` / `gemini-3.5-flash-lite` / `gemini-3-flash-preview` は型番・部品ともベクトル単独（86.0% / 80.0%）を劣化させるため本番不適。
2. **リアルタイム標準推奨 = `gemini-4-neon`**: Carbon 比で約3倍高速（8.8s / 7.3s）・35%安価ながら型番別機体 **90.0%**・部品 **86.2%**・未知 AUROC **0.970 / 0.968（部品 20/20 完全棄却）**。
3. **高コスパ・低遅延主力 = `gemini-4-hydrogen`**: 4.4s / 3.8s の高速応答で型番 **88.0%**・部品 **85.0%**・未知 AUROC **0.896 / 0.927**。2027年1月以降は `gemini-3.8-flash` と同定価（`$1.50/$7.50`）となるため長期運用の最安主力。
4. **最高精度・未知100%棄却 = `gemini-4-carbon`**: 全9モデル中唯一単体で Step 7 を上回り（87.0%・条件 90.0%）、部品 87.5%（候補内 97.2%）・型番＋部品の未登録 40/40 件を 100% 棄却（待ち時間約28秒のため非同期/精密判定向け）。
5. **Claude 5.5 再現性の確認**: `claude-sonnet-5-5` / `claude-opus-5-5` とも型番単体 **78.0%** となり、12月3日の13構成詳細検証（[`experiments/claude_rerank/`](./experiments/claude_rerank/README.md)）と小数点まで完全一致を確認。

---

## 埋め込みベースライン・前処理アブレーションの要点

- **型番識別（完成品100製品 × 11手法・Step 0→7・M-Opt 1〜5）**:
  - 11手法単体比較では古典特徴量（ORB 8% / SIFT 16%）から **SigLIP 2 Base-384（69.0%）** へ躍進。
  - 8段階累積改善で Step 0（CLIP-B/32 43.0%）→ **Step 7（SigLIP 2+1融合 ＋ BBoxクロップ ＋ Lab色度 ＋ DINOv2前景パッチ ＋ 3視点プロトタイプ）: Top-1 86.0% / Top-3 94.0% / Top-5 95.0%** に到達。
  - M-Opt 4〜5 で純粋カタログ側 CSLS（近似57件 82.5%・T3実環境 92.0%）およびゼロショット製品名テキスト融合（ベクトル未知 AUROC 0.723 → **0.807**）の有効性を確認。
- **部品識別（分解部品表80部品 × 3ソース独立・P-Step 0→5・P-Opt 1〜5）**:
  - 4製品 × 20部品 = 80部品（実写ランナー部品表・説明書モノクロ線画・切り離し単体部品のゼロリーク対応）。
  - 4方向回転不変パイプライン（P-Step 0: 55.0% → **P-Step 5: 横断 80.0% / Top-3 90.0% / Top-5 95.0% / 未知 AUROC 0.855**）。P-Opt 1 の `DINOv2-reg4 Large` パッチ＋CLAHE 併用で **Top-5 98.8%（79/80部品）**。

- **埋め込みモデル再学習（SigLIP 2・DINOv2 LoRA＋距離学習・2026-12-24 追試）**（[`experiments/finetune_benchmark/`](./experiments/finetune_benchmark/README.md)）：
  - これまでの全検証（学習なし / Zero-shot）に対し、厳格ゼロリーク2トラック（**Track 1: 完全別ガンプラ60キットのみでの未見製品汎化** / **Track 2: 登録100製品の非重複最大8視点適応**）で後半4〜6層 LoRA（更新パラメータ 0.68%〜3.16%）＋ CosFace ＋ SupCon を実測。
  - **前処理ゼロ・カタログ正面1枚のみ**の純粋コサイン類似度で、`DINOv2-Base` 23.0% → **43.0%（未見60種）/ 52.0%（登録100種, +29pt, p<10⁻⁷）**、`SigLIP 2-224` 52.0% → **74.0%（未見60種, +22pt）/ 76.0%（登録100種, +24pt）**、`SigLIP 2-384` 65.0% → **75.0% / 76.0%**（未知 AUROC 0.673 → **0.732・3視点 0.744**）、**3モデル融合（未見60種学習）Top-1 80.0%（T1 100% / T2 96% / T3 76%, p=0.0007）** を達成。

---

## ディレクトリ構成

- `docs/`: 3大タブ × サブタブ構成の統合レポート本体（`index.html`, `style.css`, `app.js`, `data/benchmark_data.json`, `assets/`）
- `dist/`:
  - `dist/gunpla-recognition-unified-report.html`: 1ファイル完結スタンドアロン統合資料
  - `dist/encrypted-report/`: AES-256-GCM 暗号化公開バンドル（`index.html`, `payload.enc`, `favicon.svg`, `robots.txt`, `.nojekyll`）
- `experiments/`:
  - `experiments/finetune_benchmark/`: 2026-12-24 SigLIP 2・DINOv2 LoRA＋距離学習 厳格ゼロリーク再学習ベンチマーク（スクリプト・生JSON・詳細レポート）
  - `experiments/smartphone_display_opt/`: 2026-12-24 スマートフォン・ディスプレイ精度改善 13仮説検証（Track 1/2/3）
  - `experiments/multimodel_vlm/`: 2026-12-06 全9モデル × 2タスク（計1,980件）生出力 JSONL・集計 `summary.json`
  - `experiments/claude_rerank/`: Claude 5.5（Opus / Sonnet / Haiku × 推論レベル）13構成・1,300判定生データ・詳細レポート
- `scripts/`:
  - マルチモデル再計測系: `prepare_multimodel_eval.py`, `score_multimodel_eval.py`, `merge_multimodel_vlm.py`
  - 型番識別系: `run_benchmarks.py`, `run_contour_bg_benchmark.py`, `run_model_advanced_opt.py`, `merge_claude_rerank_results.py` など
  - 部品識別系: `build_parts_dataset.py`, `run_parts_benchmarks.py`, `run_parts_advanced_opt.py` など
  - ビルド・検証系: `build_standalone_html.py`, `build_encrypted_site.py`, `verify_site.py`

## 画像出典・ライセンス

- ガンプラ完成品実写写真・ランナー写真・取扱説明書パーツリスト: [Dalong.net](https://www.dalong.net/)（非営利個人利用規約に基づく技術検証・資料作成利用）
- 実環境背景写真: Wikimedia Commons（CC0 / Public Domain / CC BY ライセンス）および作業台合成背景
