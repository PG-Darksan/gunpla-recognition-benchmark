# カタログ写真の枚数と角度の検証（2026-12-30）

結果の頁：https://pg-darksan.github.io/gunpla-recognition-benchmark/catalog-angle/

- `src/`：写真の取得、向きの一覧作り、判定の集計、埋め込み、分析、頁の生成
- `run_all.sh`：分析のやり直し（埋め込みの計算後）
- `results/angles.json`：写真ごとの向き（f 正面・d 斜め前・s 横・r 斜め後ろ・b 背面）と各判定。キーは `<製品番号>_<dataset_manifest_raw.json の写真の番号>`
- `results/table.txt`：角度の組み合わせ31通りの成績。`stats.*` は95%区間、`fifth.*` は5枚目の対照実験、`count*.txt` は枚数、`bg.*` は背景の扱い

写真は Dalong.net、背景は Wikimedia Commons（`docs/catalog-angle/backgrounds.json`）の物で、このフォルダには含めていません。モデルの重み（SigLIP 2 B/16-224、DINOv2-base）と埋め込みも含めていません。スクリプトは、このフォルダを `/a`、リポジトリを `/hp` として動かす前提です。
