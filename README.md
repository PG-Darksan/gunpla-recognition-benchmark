# ガンプラ画像特定Webアプリ 統合技術検証レポート（型番識別：100製品 ／ 部品識別：分解部品表80部品）

ガンプラ等の製品カタログおよび分解部品表を登録し、撮影画像から製品型番および微細単体部品を特定する Web アプリケーション（Visual Product & Parts Retrieval）について、実測データに基づき設計指針を1つのリポジトリ・1つの資料に統合した技術検証リポジトリです。

同一レポート内に **「型番識別（完成品100製品：埋め込み11手法＋M-Opt 1〜6＋Gemini VLM＋Claude 13構成）」** と **「部品識別（分解部品表80部品：上位3モデル＋P-Opt 1〜6＋Gemini VLM）」** の2つの切替タブを備えています。

---

## 統合資料の閲覧・暗号化ビルド構成（1リポジトリ完結）

本リポジトリ（`gunpla-recognition-benchmark` / Private）に、全検証コード・生結果・平文Web資料・1ファイル完結HTML・AES-256-GCM暗号化バンドルを一元管理しています。

- **① 平文インタラクティブWeb資料（ソース）**: [`docs/index.html`](./docs/index.html)（ローカルHTTPサーバーまたは Cloudflare Pages + Access 等で閲覧）
- **② 1ファイル完結スタンドアロンHTML**: [`dist/gunpla-recognition-unified-report.html`](./dist/gunpla-recognition-unified-report.html)（全画像・データ埋め込み済み。ローカルでそのままブラウザに開くだけで全タブ・全チャートを閲覧可能）
  ```bash
  python3 scripts/build_standalone_html.py dist/gunpla-recognition-unified-report.html
  ```
- **③ AES-256-GCM 暗号化公開バンドル**: [`dist/encrypted-report/`](./dist/encrypted-report/)（Web Crypto API `PBKDF2-HMAC-SHA256` 600,000回反復 ＋ `AES-256-GCM` により HTML / CSS / JS / JSON / 全画像を単一バイナリ `payload.enc` に暗号化。GitHub Pages 等へそのまま配置可能。*※閲覧パスワード自体はリポジトリに保存しません*）
  ```bash
  REPORT_PASSWORD='<共有パスワード>' python3 scripts/build_encrypted_site.py dist/encrypted-report
  ```
- *(参考)* Cloudflare Pages ＋ Cloudflare Access（Zero Trust）構成ガイドも [`CLOUDFLARE_ACCESS_SETUP.md`](./CLOUDFLARE_ACCESS_SETUP.md) に同梱しています。

---

## タブ1：型番識別（完成品100製品 × 11手法・8段階アブレーション ＋ Gemini / Claude 実測）

### 1. データセット構成
- **カタログ製品**: 実在ガンプラ **100製品**（HG 58 / RG 26 / MG 15 / PG 1、うち同一機体異グレード・色違いの近似クラスタ 57製品）
- **マルチビュー拡張カタログ**: 正面・背面・斜めの **3視点 × 100製品 = 300枚**（M-Opt 2 では 5視点 500枚も検証）
- **評価画像**: **100件**（4難易度ティア × 各25件：T1 ポーズ変化 / T2 近接・部分 / T3 実環境背景 / T4 高難度・強角度劣化）
- **カタログ外（未登録製品）テスト**: **20件**（近似高難度10件＋独立機体10件）

### 2. 主要な実測結果（完成品）
- **11手法比較（カタログ1枚・生画像）**: 古典特徴量（ORB 8.0% / SIFT 16.0% / HSV 27.0%）、教師ありCNN（ResNet-50 21.0% / ConvNeXt-S 45.0%）、自己教師ありViT（DINOv2-B Global 22.0%、前景パッチMaxSim化で 25.0% → 38.0%）、Vision-Language（CLIP-B/32 43.0% / CLIP-B/16 45.0% / SigLIP 1 65.0% / **SigLIP 2 Base-384 69.0%**）。
- **8段階累積アブレーション（Step 0 → Step 7）**:
  - Step 0（CLIP-B/32・生画像・1枚）: **Top-1 43.0% / Top-3 64.0%**
  - Step 6（1枚到達点：SigLIP 2+1 融合 ＋ BBoxクロップ・Letterbox TTA ＋ 前景Lab色度 ＋ DINOv2パッチ）: **Top-1 84.0% / Top-3 90.0%**
  - **Step 7（ベクトル最終構成：＋3視点プロトタイプ統合）**: **Top-1 86.0%（+43.0pt） / Top-3 94.0% / Top-5 95.0% / MRR 0.902**（未知検知 AUROC 0.723）
- **Gemini 2段階照合 ＋ 適応型・赤輪郭線（計920件ブラインド実測）**:
  - **100件一括直接照合**: Flash 82.0% / Pro 80.0%（入力 9,800 tok・異グレード誤認 13〜14件）。
  - **Step 7 Top-5 ＋ 低マージン条件付き照合（対象率45%）**: Flash **88.0%**（約¥80/1k件・AUROC 0.938）、Pro **89.0%**（AUROC 0.971）。
  - **適応型・赤輪郭線（雑多背景 `bg_std > 30` のみ自動付与）**: **Flash / Pro 双方とも条件付き45%照合で Top-1 91.0%**（AUROC Flash 0.961 / Pro 0.974）に到達。
- **負の検証結果（精度劣化要因）**:
  1. DINOv2 グローバル埋め込みは関節可動モデルの姿勢差により 22.0% に留まるため、上位12候補の前景パッチMaxSimリランク専用とする構成が適切です。
  2. ピクセル背景消去（IS-Net）は白色装甲を侵食し SigLIP 2 が 69.0% → 47.0%（-22.0pt）へ低下するため、1次検索では被写体 BBox クロップ＋Letterbox 変換を採用します。
  3. カタログ平均中心化・CSLS は 79.0% → 68.0%（-11.0pt）へ低下するため不採用とします。

### 3. 追加精度向上検証（M-Opt 1〜6：大型化・5視点・純粋CSLS・テキスト融合・2視点VLM）
- **M-Opt 1（大型化スケール則）**: 1視点単体では `SigLIP 2 Base (72.0%, AUROC 0.728)` → `Large-384 (70.0%, Top-3 92.0%, AUROC 0.775)` → `SO400M-14 (72.0%, AUROC 0.787)` と未登録分離性能が大幅向上する一方、大型単体は同MS異グレード誤認が増加する（6件→11〜13件）ため、`Base` の細部感度と融合する異スケール構成が有効と確認されました。
- **M-Opt 2（5視点拡張）**: 単体モデルでは `SigLIP 2 Base`（76.0% → **78.0%**）・`SigLIP 1 Base`（78.0% → **80.0%**）とも 5視点ハイブリッドで +2.0pt 向上。
- **M-Opt 3（上半身ズーム）**: 同MS異グレード誤認の低減に寄与する一方、強傾き・アクション姿勢で武装・下半身が欠落し AUROC が低下するため一律混合は不採用。
- **M-Opt 4（平均中心化と純粋CSLSの原因切分）**: カタログ平均中心化単独で 82.0% → **73.0%（-9.0pt）** へ急落したのに対し、平均中心化を除外した**純粋カタログ側 CSLS** は崩壊せず、大型4系統＋`DINOv2-reg4 Large` パッチ＋Lab 併用で **Top-1 86.0% / Top-5 96.0% / 近似57件 82.5% / 異グレード誤認 4件 / T3実環境 92.0%** を達成。
- **M-Opt 5（ゼロショット製品名テキスト融合・クエリ追加推論 0ms）**: `SO400M-14` の製品名テキスト単体（カタログ画像 0 枚）が **Top-1 37.0% / Top-5 76.0%** を記録し、画像融合へ 10% 加えるのみでベクトル単独の未登録検知 AUROC が 0.723 → **0.807（+0.084）** へ大幅向上（一方、抽象的なグレード形容詞テキストは 79.0% へ低下）。
- **M-Opt 6（2視点並置 VLM シート・計240ブラインド実測）**: 同一3タイル枠に5候補×2視点（計10小画像）を圧縮配置すると1候補あたりの解像度低下により Top-1 は Flash 83.0% / Pro 84.0%（異グレード誤認 8〜10件）へ低下する負の知見を得た一方、Pro の未登録検知は **AUROC 0.975（高難度近似未知 0.987・19/20棄却）** の最高値を記録。

### 4. Claude マルチモーダルLLM リランク検証（13構成・1,300判定：[`experiments/claude_rerank/`](./experiments/claude_rerank/README.md)）
- **検証条件**: Step 7 候補＋同一機体グループ候補（平均4.67候補・候補再現率 96.0%）を、Claude 3モデル（Opus / Sonnet / Haiku）× 推論レベル（`low / medium / high / xhigh / max`）の **13構成 × 100問** でブラインド再判定（T3/T4は公開サムネイル340px入力の制約あり）。
- **単体精度・推論レベル**: 単体で公開 Step 7（86.0%）を上回る構成はなく、最高は **Opus / max 83.0%**（McNemar p=0.607・28秒/問・\$65.05/1k問）、次いで **Sonnet / xhigh 81.0%**、**Sonnet / high 80.0%**。`Sonnet / max` は思考が128K上限に到達し 76.0% へ低下、Haiku は 42〜50% で不向き。
- **正反対の誤り相補性**:
  - Claude 新規誤りの **85〜89%**（Opus 53/62件・Sonnet 54/61件）は「同一機体の別グレード取り違え」で、局所テクスチャ照合（DINOv2パッチ）に劣る。
  - 一方、埋め込みの「別機体誤認」は Claude が高再現性で修正（ダブルオークアンタ 10/10、Mk-IIティターンズ 9/10、陸戦型ガンダム 6/10）。
- **ハイブリッド＆運用指針**: 事前の「high確信度のみ採用」（較正正答率 **474/475 = 99.8%**）は全10構成で **87.0%**、事後分析の「別機体変更のみ採用」は **Sonnet high/xhigh で 89.0%（Oracle 92.0%）**。標準本番は **Step 7 ＋ Gemini Flash 適応型赤輪郭線（91.0%）** を第一推奨とし、Claude 併用時は Sonnet low〜high での別機体変更限定ルールを新規評価データで追試する方針が合理的。
- **副次的なデータ品質発見**: K019（全身写真欠落）・K004/K015（比較用タバコ箱写り込み）・評価写真6件の選択再現性課題を特定。

---

## タブ2：部品識別（分解部品表80部品 × 3ソース独立収集 ＋ Gemini VLM実測）

型番識別で有効性が確認された上位モデル（**SigLIP 2 / SigLIP 1 / DINOv2-B** および **Gemini Flash / Pro**）と最良前処理条件に絞り込み、**分解部品表のカタログ登録と微細単体部品照合**を検証しました。

### 1. データセット構成（ゼロリーク3ソース独立対応）
- **対象カタログ**: 4製品（`HGUC RX-78-2 REVIVE` / `HGUC シャア専用ザクII REVIVE` / `HG ガンダムエアリアル` / `HGCE エールストライクガンダム`）× 各20部品 = **80部品**（有彩色外装・白/単色外装・濃灰フレーム・武装 各20部品）。
- **2種類の部品表カタログ**:
  - **形式A（実写ランナー部品表）**: 切り離し前の実写ランナー全体写真から各部品領域を切り出し登録。
  - **形式B（公式取扱説明書パーツリスト）**: 同梱マニュアルのモノクロ線画パーツリストから各部品領域を登録。
- **評価クエリ**: ランナーとは別撮影の切り離し済み単体部品写真から抽出。3段階の環境難易度（P-T1 スタジオ基準 27件 / P-T2 任意回転±25〜165°＋照明変化 27件 / P-T3 カッティングマット・木目机・ESDマット作業台 26件）に加え、同一全80部品×3環境（計240照合）も計測。
- **未登録（カタログ外）部品**: **20部品**（高難度近似10件＋独立機体10件）。

### 2. 主要な実測結果（分解部品照合）
- **4方向回転不変性（0°/90°/180°/270°）と6段階累積アブレーション（P-Step 0 → P-Step 5）**:
  - P-Step 0（SigLIP 2・生画像・0°単一）: 横断 Top-1 **55.0%** / Top-5 87.5% / 製品内20部品 65.0%
  - P-Step 4（＋BBox・4方向回転・SigLIP 2+1融合・前景Lab色度）: 横断 Top-1 **81.2%** / 製品内 **85.0%** / MRR 0.864
  - **P-Step 5（＋DINOv2 4方向パッチMaxSim統合）**: 横断 Top-1 **80.0%** / **Top-3 90.0%** / **Top-5 95.0%** / 製品内 **83.8%** / 未知検知 AUROC **0.855**
- **Gemini Flash / Pro 2段階照合（計764件ブラインド実測）**:

| 方式 | 構成（カタログ形式） | 横断 Top-1 | P-T1 / P-T2 / P-T3 | 未知検知 AUROC | 未知直接棄却 | 費用 / 1,000件（標準 / 最適化） |
|---|---|---:|---|---:|---:|---:|
| ベクトル単独 | P-Step 5（実写ランナー） | **80.0%** | 88.9 / 77.8 / 73.1 | 0.855 | — | **¥0** |
| ベクトル強化 | P-Step 5 ＋ **DINOv2-reg4 Large パッチ** | **81.2%** | Top-5 **97.5%** / 製品内 **86.2%** | 0.847 | — | **¥0** |
| 2段階（従来基準48%） | P-Step 5 ＋ Gemini Flash（無整列 Top-5） | 85.0% | 92.6 / 77.8 / 84.6 | 0.961 | 20 / 20 | ¥67（思考OFF ¥25） |
| 2段階（P-Opt 6・41%） | **自動回転整列 Top-5 ＋ Gemini Flash（標準推奨）** | **90.0%** | **92.6 / 81.5 / 92.3** | **0.964** | **20 / 20** | **¥58（思考OFF ¥27）** |
| 2段階（P-Opt 6・41%） | **自動回転整列 Top-5 ＋ Gemini Pro（最高精度）** | **91.2%** | 88.9 / **85.2** / **92.3** | 0.963 | **20 / 20** | ¥382（低思考 ¥171） |
| 2段階（P-Opt 6・閉集合） | 自動回転整列 Top-8 ＋ Gemini Flash（常時） | **90.0%** | **96.3** / 77.8 / **96.2** | 0.919 | 17 / 20 | ¥163（思考OFF ¥76） |
| 2段階（線画カタログ） | 説明書線画 Top-5 ＋ Gemini Pro | 35.0% | 44.4 / 33.3 / 26.9 | — | — | ¥1,271 |

### 3. 追加精度向上検証（P-Opt 1〜6：微細部品の6軸アブレーション）
- **P-Opt 1〜4**: `DINOv2-reg4 Large` パッチ換装で **横断 81.2% / Top-5 97.5% / 製品内 86.2%**、CLAHE融合で **Top-5 98.8%（79/80部品）**、4方向回転が最適（8方向は斜め余白で低下）、`SigLIP 2 Large` 18%融合でベクトル未知AUROC **0.871**。
- **P-Opt 5**: 説明書モノクロ線画のXDoG変換上限は 20.0% に留まり、図面単体保有時は「Tab 1 型番特定 → 説明書1ページ図面直接VLM（75.0%）」が最適。
- **P-Opt 6（計300ブラインド実測）**: 自動回転整列＋2出力分離スキーマにより追加API費用 ¥0 のまま **Flash 条件付 90.0%（AUROC 0.964・未登録 20/20棄却）／ Pro 条件付 91.2%** 到達。

---

## ディレクトリ構成

- `docs/`: デュアルタブ統合レポート本体（`index.html`, `style.css`, `app.js`, `data/benchmark_data.json`, `assets/`）
- `dist/`:
  - `dist/gunpla-recognition-unified-report.html`: 全画像・データ埋め込み済みの1ファイル完結スタンドアロン統合資料
  - `dist/encrypted-report/`: AES-256-GCM 暗号化済み公開用バンドル（`index.html`, `payload.enc`, `favicon.svg`, `robots.txt`, `.nojekyll`）
- `experiments/claude_rerank/`: Claude Opus / Sonnet / Haiku × 推論レベル別リランク検証（13構成・全52バッチ生データ・集計スクリプト・詳細レポート）
- `scripts/`:
  - 型番識別系: `run_benchmarks.py`, `run_contour_bg_benchmark.py`, `prepare_vlm_blind_eval.py`, `prepare_vlm_contour_eval.py`, `merge_vlm_results.py`, `merge_contour_bg_results.py`, `prepare_model_multiview5.py`, `run_model_advanced_opt.py`, `run_gpt_eval.py`, `merge_claude_rerank_results.py`
  - 部品識別系: `build_parts_dataset.py`, `run_parts_benchmarks.py`, `run_parts_advanced_opt.py`, `merge_parts_vlm_results.py`
  - 統合・ビルド・検証系: `score_advanced_vlm.py`, `merge_advanced_opt_results.py`, `build_gpt_download_packs.py`, `build_standalone_html.py`, `build_encrypted_site.py`, `verify_site.py`
- `CLOUDFLARE_ACCESS_SETUP.md`: Cloudflare Pages / Access 限定公開構成の参考手順

## 画像出典・ライセンス

- ガンプラ完成品実写写真・ランナー写真・取扱説明書パーツリスト: [Dalong.net](https://www.dalong.net/)（非営利個人利用規約に基づく技術検証・資料作成利用）
- 実環境背景写真: Wikimedia Commons（CC0 / Public Domain / CC BY ライセンス）および作業台合成背景
