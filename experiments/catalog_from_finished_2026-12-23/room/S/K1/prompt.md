# 作業指示
あなたはプラモデルの部品カタログを作るワーカーです。渡すのは完成品（組み立て済み）の写真だけです。

使ってよいツールは Read と Write だけです。下に挙げたファイル以外は一切読まないでください。ディレクトリの一覧表示・検索、シェルコマンド、Web 検索、Web アクセスは禁止です。

1. 共通仕様を Read: /tmp/claude-0/s/261607477830/scratchpad/room/spec_gen.md
2. 写真を全部 Read（並列で）: 
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_01.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_02.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_03.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_04.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_05.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_06.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_07.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_08.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_09.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_10.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_11.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_12.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_13.jpg
   - /tmp/claude-0/s/261607477830/scratchpad/room/S/K1/photo_14.jpg
   この製品の名前は「HGUC RX-78-2 ガンダム (REVIVE)」です。知識も使って構いません。
3. 写真をよく観察し、仕様どおりの部品カタログを作る。写真で分割線・色の境目・段差を確認し、どこで部品が分かれているかを判断すること。
   - 写真に写っている部品は `basis` を "visible" とし、`photo` にはその部品が最も大きくはっきり写っているファイル名（例 "photo_08.jpg"）、`bbox` にはその写真の中で部品だけをぴったり囲む枠を [x0, y0, x1, y1] で入れる。座標は画像の左上を原点とし、幅・高さをそれぞれ 0〜1000 に正規化した整数。
   - 左右 2 個ある部品は、よく見えるほう 1 個だけを囲む。
   - 写真に写っていないが構造上あるはずの部品は `basis` を "inferred"、`photo` と `bbox` を null とする。
4. /tmp/claude-0/s/261607477830/scratchpad/room/S/out/K1.json へ Write する。形式は {"kit": "K1", "entries": [ ... ]}（正しい JSON、コメントなし）。

終わったら項目数だけを 1 行で返答してください。
