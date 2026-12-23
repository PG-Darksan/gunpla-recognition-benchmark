# 作業指示: 各部品が完成品の外からどれだけ見えるかの判定
プラモデル 4 製品（K1〜K4）について、単体の部品 20 個ずつと、完成品の写真 14 枚ずつを見比べ、組み上がった状態でその部品が写真のどれかに写っているかを判定します。
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は読まないでください。

1. 部品の一覧を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/gt/parts.json（id と公式の部品名）
2. 部品の画像を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/gt/K1.jpg 〜 K4.jpg（各マスの左がランナー上の写真、右が切り離した写真）
3. 完成品写真を Read（並列で。製品ごとに部品画像と見比べる）: /tmp/claude-0/s/261607477830/scratchpad/room/C/K1/photo_01.jpg 〜 photo_14.jpg、K2・K3・K4 も同じ
4. 80 部品それぞれを次の 3 段階で判定する。
   - "full": 部品の表側の大半が、写真のどれか 1 枚で直接見える
   - "partial": 一部だけ見える（他の部品に半分以上隠れている、縁や隙間からのぞく程度、左右貼り合わせの内側が見えないなどは表側基準で判断）
   - "hidden": どの写真でもほぼ見えない（内部に完全に隠れている）
   迷ったら見える面積で決める。`photo` にいちばんよく見える写真名、見えないなら null。
5. /tmp/claude-0/s/261607477830/scratchpad/room/V/out/vis.json へ Write: {"P01": {"vis": "full", "photo": "K1/photo_08.jpg"}, ... "P80": ...}（正しい JSON）
終わったら full / partial / hidden の件数だけを返答してください。
