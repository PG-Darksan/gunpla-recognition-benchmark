# ガンプラ等の製品特定Webアプリ 技術検証レポート（100カタログ × 100評価画像）

ガンプラなどのカタログ画像を登録し、ユーザー撮影の評価画像から製品を特定するWebアプリ（Visual Product Retrieval）において、**「どうすれば高い特定精度が出るのか」**を実測データで検証した技術資料・ベンチマークリポジトリです。

## 公開・アクセス制限構成（Private リポジトリ ＋ Cloudflare Pages / Access）

本リポジトリは **Private リポジトリ** として管理し、**Cloudflare Pages（出力ディレクトリ：`docs`）＋ Cloudflare Access（Zero Trust）** により、`hisatasan1@gmail.com` および `*@terrasky.com` 認証済みユーザーのみ閲覧できる限定公開を想定しています。

- 詳細な公開・アクセス制御設定手順は [`CLOUDFLARE_ACCESS_SETUP.md`](./CLOUDFLARE_ACCESS_SETUP.md) を参照してください。
- `docs/_headers` により検索エンジン非インデックス（`X-Robots-Tag: noindex, nofollow`）および共有キャッシュ防止（`Cache-Control: private, no-store`）を設定しています。

## 主要な実測結果サマリー

- **データセット構成**:
  - カタログ製品: 実在ガンプラ **100製品**（HG 58 / RG 26 / MG 15 / PG 1、うち同MS異グレード・色違いの近似クラスタ 57製品）
  - マルチビュー拡張カタログ: 正面・背面・斜めの **3アングル × 100製品 = 300枚**
  - 評価画像: **100件**（4難易度ティア × 各25件：T1 ポーズ変化 / T2 近接・部分 / T3 実環境背景 / T4 高難度・強角度劣化）
  - カタログ外（未知製品）テスト: **20件**（近似高難度10件＋独立機体10件）
- **比較モデル（全11手法・カタログ1枚生画像）**:
  - 古典特徴量: ORB (`8.0%`) / SIFT + RANSAC (`16.0%`) / HSV空間ヒストグラム (`27.0%`)
  - 教師ありCNN: ResNet-50 (`21.0%`) / ConvNeXt-Small 384 (`45.0%`)
  - 自己教師ありViT: DINOv2 ViT-B/14 Global (`22.0%`) / DINOv2 ViT-S/14 Global (`29.0%`) *(※DINOv2-B は前景パッチMaxSim化で `25.0% → 38.0%` へ +13.0pt)*
  - Vision-Language: CLIP ViT-B/32 (`43.0%`) / CLIP ViT-B/16 (`45.0%`) / SigLIP Base-384 (`65.0%`) / **SigLIP 2 Base-384 (`69.0%`)**
- **8段階 累積アブレーション結果（Step 0 → Step 7）**:
  - Step 0（CLIP ViT-B/32・生画像・1枚）: **Top-1 43.0% / Top-3 64.0%**（T3 24% / T4 8%）
  - Step 6（カタログ1枚到達点：SigLIP 2+1融合＋BBoxクロップ＋Letterbox/TTA＋前景Lab色彩＋DINOv2パッチリランク）: **Top-1 84.0% / Top-3 90.0% / MRR 0.879**
  - **Step 7（最終推奨構成：＋3アングル・マルチビュー統合）**: **Top-1 86.0%（+43.0pt・2.0倍） / Top-3 94.0% / Top-5 95.0% / MRR 0.902**（T1 92% / T2 96% / **T3 84%** / **T4 72%** / 近似57件 82.5%）
- **実測で判明した3つの落とし穴（ネガティブ検証）**:
  1. **DINOv2 グローバル埋め込みの罠**: 関節可動モデルでは 2D ポーズ差に引きずられ `22.0%` に低迷 → **Top-12 前景空間パッチMaxSim リランク専用**に使うと真価を発揮。
  2. **白ガンプラ・ピクセル背景消去（rembg）の罠**: IS-Net ピクセル消去は白装甲を侵食し SigLIP 2 が `69.0% → 47.0% (-22.0pt)` へ暴落 → **自然画素を保つ被写体検出BBoxクロップ（5/5モデル全員改善）＋ Letterbox（単体 +6.0pt）**が正解。
  3. **カタログ平均中心化＆CSLS の罠**: 白スタジオ平均減算と近似クラスタ過減点により 3面 SigLIP 2 が `79.0% → 68.0% (-11.0pt)` へ悪化 → ガンプラDBでは素直な L2正規化コサイン空間＋3視点プロトタイプ平均が最適。
- **追加検証: Claude による Step 7 候補のリランク（[`experiments/claude_rerank/`](./experiments/claude_rerank/README.md)）**:
  - **単体:** 13 構成（Opus / Sonnet / Haiku × 推論レベル）のどれも 86% を超えなかった。最高は Opus / max の 83%。推論レベルを上げても精度はほぼ横ばいで、時間と費用だけが増えた。
  - **得意・不得意:** Claude は「別の機体との取り違え」の修正に強く、「同じ機体のグレード違い」の判別に弱い。
  - **組み合わせ:** 役割を分けると最大 89%（+3pt）になった。ただし事後分析なので、別の評価データでの検証が必要。
  - 応答時間、トークン数、費用の概算も同ページに記載している。

## ディレクトリ構成

- `docs/`: Cloudflare Pages 公開用静的サイト一式（`index.html`, `style.css`, `app.js`, `_headers`, `data/benchmark_data.json`, `assets/`）
- `scripts/`: データ収集・背景合成・推論前処理・ベンチマーク検証・Playwright描画検証スクリプト一式
- `experiments/claude_rerank/`: Claude による候補リランク検証（データ再構築・コンタクトシート生成・集計スクリプトと結果）
- `CLOUDFLARE_ACCESS_SETUP.md`: `hisatasan1@gmail.com` / `*@terrasky.com` 限定公開のセットアップ手順

## 画像出典・ライセンス

- ガンプラ組み立て実写写真: [Dalong.net](https://www.dalong.net/)（非営利個人利用における自由複製・改変許可規約に基づき、非営利の技術検証・教育資料として利用）
- 実環境背景写真（Tier 3 / Tier 4 合成用）: Wikimedia Commons（CC0 / Public Domain / CC BY ライセンス）
