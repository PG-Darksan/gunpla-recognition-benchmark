# 作業指示: 生成カタログの採点（網羅性）
あるプラモデルについて、公式の部品 20 個（正解）と、別々に作られた部品カタログ 5 種類（V1〜V5）があります。正解の各部品が、それぞれのカタログに載っているかを判定してください。どのカタログがどう作られたかは知らされていません。先入観なく同じ基準で採点してください。
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は読まないでください。

1. 正解の部品名を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/parts.json
2. 正解の部品画像を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/gt.jpg（各マスの左がランナー上、右が切り離した単体）
3. カタログ V1〜V5 を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V1.json 〜 /tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V5.json。切り出し画像があるものは /tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V1.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V2.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V3.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J1/K2/V4.jpg も Read（# の番号が no に対応）
4. カタログごとに、20 部品それぞれについて最もよく対応する項目を 1 つ選び、`level` を付ける。
   - "exact": その項目は、この成形部品 1 種類だけを指している（名称の違い、左右の違いは問わない）
   - "group": その項目は、この部品を含むより大きなまとまりを指している（例: 正解は前半分だけなのに、項目は前後を合わせた胸全体）
   - "none": 対応する項目がない（場所・色・形のどれかが明らかに違うものは対応とみなさない）
   名前が似ているだけで選ばず、部品の画像の形・色と、項目の location・color・shape・切り出し画像が矛盾しないかを確かめる。
5. /tmp/claude-0/s/261607477830/scratchpad/room/judge/out/J1_K2_sonnet.json へ Write: {"V1": {"P01": {"no": 12, "level": "exact"}, "P02": {"no": null, "level": "none"}, ...20 件}, "V2": ..., "V5": ...}（正しい JSON）
終わったら「done」とだけ返答してください。
