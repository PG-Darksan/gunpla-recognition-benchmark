# ガンプラ等の製品特定Webアプリ 技術検証レポート（100カタログ × 100評価画像 ＋ Gemini VLM実測）

ガンプラなどのカタログ画像を登録し、ユーザー撮影の評価画像から製品を特定するWebアプリ（Visual Product Retrieval）において、**「どうすれば高い特定精度が出るのか」**を **11種の埋め込みモデル × 8段階アブレーション ＋ Gemini 2.5 Flash / Pro による440件ブラインド照合** の実測データで検証した技術資料・ベンチマークリポジトリです。

## 公開・アクセス制御構成（共通パスワード暗号化 ＋ GitHub Pages）

本リポジトリ（`gunpla-recognition-benchmark`）はソース・検証スクリプト管理用の **Private リポジトリ** として運用し、公開レポートは **クライアントサイド AES-256-GCM 暗号化バンドル** として別リポジトリ（`gunpla-recognition-report`）の GitHub Pages にデプロイしています。

- **公開ページURL**: `https://pg-darksan.github.io/gunpla-recognition-report/`
- **暗号化方式**: Web Crypto API（`PBKDF2-HMAC-SHA256` 600,000回反復 ＋ `AES-256-GCM`）により、HTML / CSS / JS / `benchmark_data.json` / 全画像を1つの暗号化バイナリ（`payload.enc`）にパッキング。公開リポジトリには平文テキスト・画像を一切含めず、正しいパスワード入力時のみブラウザメモリ上で復号・描画します（他のPC・スマートフォンからGitHubアカウントや組織招待なしで閲覧可能）。
- **暗号化ビルドコマンド**:
  ```bash
  REPORT_PASSWORD='<共有パスワード>' python3 scripts/build_encrypted_site.py /path/to/gunpla-id-pages
  ```
- *(参考)* Cloudflare Pages ＋ Cloudflare Access（Zero Trust）構成のガイドも [`CLOUDFLARE_ACCESS_SETUP.md`](./CLOUDFLARE_ACCESS_SETUP.md) に同梱しています。

## 主要な実測結果サマリー

### 1. データセット構成
- **カタログ製品**: 実在ガンプラ **100製品**（HG 58 / RG 26 / MG 15 / PG 1、うち同MS異グレード・色違いの近似クラスタ 57製品）
- **マルチビュー拡張カタログ**: 正面・背面・斜めの **3アングル × 100製品 = 300枚**
- **評価画像**: **100件**（4難易度ティア × 各25件：T1 ポーズ変化 / T2 近接・部分 / T3 実環境背景 / T4 高難度・強角度劣化）
- **カタログ外（未知製品）テスト**: **20件**（近似高難度10件＋独立機体10件）

### 2. 埋め込み検索 11手法比較 ＆ 8段階累積アブレーション（Step 0 → Step 7）
- **11手法比較（カタログ1枚・生画像）**:
  - 古典特徴量: ORB (`8.0%`) / SIFT + RANSAC (`16.0%`) / HSV空間ヒストグラム (`27.0%`)
  - 教師ありCNN: ResNet-50 (`21.0%`) / ConvNeXt-Small 384 (`45.0%`)
  - 自己教師ありViT: DINOv2 ViT-B/14 Global (`22.0%`) / DINOv2 ViT-S/14 Global (`29.0%`) *(※DINOv2-B は前景パッチMaxSim化で `25.0% → 38.0%` へ +13.0pt)*
  - Vision-Language: CLIP ViT-B/32 (`43.0%`) / CLIP ViT-B/16 (`45.0%`) / SigLIP Base-384 (`65.0%`) / **SigLIP 2 Base-384 (`69.0%`)**
- **累積アブレーション**:
  - Step 0（CLIP ViT-B/32・生画像・1枚）: **Top-1 43.0% / Top-3 64.0%**（T3 24% / T4 8%）
  - Step 6（カタログ1枚到達点：SigLIP 2+1融合＋BBoxクロップ＋Letterbox/TTA＋前景Lab色彩＋DINOv2パッチリランク）: **Top-1 84.0% / Top-3 90.0% / MRR 0.879**
  - **Step 7（ベクトル最終構成：＋3アングル・マルチビュー統合）**: **Top-1 86.0%（+43.0pt） / Top-3 94.0% / Top-5 95.0% / MRR 0.902**（T1 92% / T2 96% / T3 84% / T4 72% / 近似57件 82.5% / 未知検知 AUROC 0.723）

### 3. マルチモーダルLLM（Gemini）ブラインド照合実測（全440件）
製品名・正解ラベルを完全秘匿し候補順・カタログ番号をランダムシャッフルした画像シートで、**Direct-100（100カタログ直接照合）** と **Pattern C（Step 7 Top-5 ＋ VLM 2段階照合、未知20件含む120件）** を実測しました。費用は Google AI Studio 公式 Gemini 2.5 単価（1 USD = 150円、画像768×768タイル=258トークン計算）に基づく概算です。

| 方式 | 構成 | Top-1 | T1 / T2 / T3 / T4 | 近似57件 | 未知検知 AUROC | 応答時間（実測 / API推計） | トークン (In / Out) | 費用 / 1,000件（標準 / 最適化） |
|---|---|---:|---|---:|---:|---|---:|---:|
| ベクトル検索 | Step 7 単体（SigLIP 2+1＋3面＋パッチ＆Lab） | **86.0%** | 92 / 96 / 84 / 72 | 82.5% | 0.723 | GPU ~0.09s / CPU ~3.2s | 0 / 0 | **¥0** |
| VLM単独 (100枚) | **Gemini Flash 単独**（4シート100枚直接照合） | **82.0%** | 84 / 96 / 72 / 76 | 71.9% | — | 実測 10.2s (API 3–6s) | 9,800 / 450 | ¥610 (キャッシュ ¥234) |
| VLM単独 (100枚) | **Gemini Pro 単独**（4シート100枚直接照合） | **80.0%** | 84 / 84 / 72 / **80** | 70.2% | — | 実測 24.4s (API 8–16s) | 9,800 / 1,100 | ¥3,488 (キャッシュ ¥1,920) |
| 2段階 (全件) | **Pattern C: Step 7 Top-5 + Gemini Flash** | **86.0%** | **100 / 100** / 76 / 68 | 80.7% | **0.938** | 実測 10.5s (API 1.5–3s) | 1,050 / 350 | ¥179 (思考OFF ¥70) |
| 2段階 (全件) | **Pattern C: Step 7 Top-5 + Gemini Pro** | **88.0%** | **100 / 100** / 84 / 68 | 84.2% | **0.971** | 実測 30.5s (API 5–12s) | 1,050 / 900 | ¥1,547 (低思考 ¥797) |
| 2段階 (条件発動) | **Step 7 + Gemini Flash 僅差45%発動** | **88.0%** | **100 / 100** / 80 / 72 | 84.2% | **0.938** | 実測平均 4.7s (API 0.8–1.5s) | 472 / 157 | **¥80 (思考OFF ¥31)** |
| 2段階 (条件発動) | **Step 7 + Gemini Pro 僅差45%発動** | **89.0%** | **100 / 100** / 84 / 72 | **86.0%** | **0.971** | 実測平均 13.7s (API 2.5–5.5s) | 472 / 405 | **¥696 (低思考 ¥359)** |

- **最大のブレークスルー**:
  1. **VLM単独（100枚直接照合）より「Step 7 Top-5 ＋ Gemini 2段階」が精度・速度・コストすべてで圧勝**（Top-1 `80〜82% → 88〜89%`、入力トークン `9,800 → 1,050` 約1/10、条件発動でさらに約1/20）。
  2. **未知製品（カタログ外）検知 AUROC が `0.723 → 0.971`（+0.248）へ劇的改善**し、20件中19件（95%）を正しく「該当なし」と棄却可能に。
  3. **Claude / GPT モデルとの横並び比較**: 本実行環境では `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` が未設定のため未計測ですが、同一ブラインドシート上で Gemini / Claude / GPT を自動計測・レイテンシ＆実トークン記録できる再現スクリプト [`scripts/eval_external_vlms.py`](./scripts/eval_external_vlms.py) を同梱しています。

### 4. 実測で判明した3つの落とし穴（ネガティブ検証）
1. **DINOv2 グローバル埋め込みの罠**: 関節可動モデルでは 2D ポーズ差に引きずられ `22.0%` に低迷 → **Top-12 前景空間パッチMaxSim リランク専用**に使うと真価を発揮。
2. **白ガンプラ・ピクセル背景消去（rembg）の罠**: IS-Net ピクセル消去は白装甲を侵食し SigLIP 2 が `69.0% → 47.0% (-22.0pt)` へ暴落 → **自然画素を保つ被写体検出BBoxクロップ（5/5モデル全員改善）＋ Letterbox（単体 +6.0pt）**が正解。
3. **カタログ平均中心化＆CSLS の罠**: 白スタジオ平均減算と近似クラスタ過減点により 3面 SigLIP 2 が `79.0% → 68.0% (-11.0pt)` へ悪化 → ガンプラDBでは素直な L2正規化コサイン空間＋3視点プロトタイプ平均が最適。

## ディレクトリ構成

- `docs/`: レポート本体（`index.html`, `style.css`, `app.js`, `_headers`, `data/benchmark_data.json`, `assets/`）
- `scripts/`:
  - `run_benchmarks.py`: 11手法・8段階アブレーション・前処理マトリクス・Open-Set ベンチマーク本体
  - `prepare_vlm_blind_eval.py`: ブラインド照合シート生成（Direct-100 / Pattern C）
  - `merge_vlm_results.py`: VLMブラインド予測の採点・AUROC・コスト集計および `docs/data/benchmark_data.json` 反映
  - `eval_external_vlms.py`: 外部 API（Gemini / Claude / OpenAI GPT）同一条件ベンチマーク実行スクリプト
  - `build_encrypted_site.py`: AES-256-GCM 暗号化 GitHub Pages サイトビルダー
  - `verify_site.py`: Playwright による自動DOM・画像・レスポンシブ描画検証スクリプト
- `CLOUDFLARE_ACCESS_SETUP.md`: Cloudflare Pages / Access 限定公開構成の参考手順

## 画像出典・ライセンス

- ガンプラ組み立て実写写真: [Dalong.net](https://www.dalong.net/)（非営利個人利用における自由複製・改変許可規約に基づき、非営利の技術検証・教育資料として利用）
- 実環境背景写真（Tier 3 / Tier 4 合成用）: Wikimedia Commons（CC0 / Public Domain / CC BY ライセンス）
