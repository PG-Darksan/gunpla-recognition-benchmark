# 作業指示: 生成カタログの採点（正しさと画像の質）
あるプラモデルの部品カタログ（完成品写真から作られたもの）の全項目を、実物の部品写真と照合して採点してください。
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は読まないでください。

1. カタログを Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/catalog.json
2. 切り出し画像を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/crops.jpg（# の番号が no に対応。画像のない項目もある）
3. 実物の全部品をバラして並べた写真を Read: /tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_arm.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_back.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_body.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_gun.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_head.jpg、/tmp/claude-0/s/261607477830/scratchpad/room/judge/J2/K4/j_leg.jpg
4. 項目ごとに 2 つを判定する。
   `verdict`:
   - "single": 実物に対応する成形部品が 1 種類あり、項目はそれだけを指している
   - "merged": 実物では 2 種類以上に分かれている部品を 1 項目にまとめている
   - "wrong": 対応する部品が実物に存在しない（分割の仕方や形・色が明らかに違う）
   - "duplicate": 他の項目と同じ実物部品を指している（後の番号のほうを duplicate とする）
   - "unsure": 写真からは判断できない
   `crop`（画像がある項目だけ。ない場合は null）:
   - "good": その部品が画像の主役で、形の大半が写っている
   - "partial": 写ってはいるが、大きく欠ける・他の部品のほうが目立つ
   - "wrong": その部品が写っていない
5. /tmp/claude-0/s/261607477830/scratchpad/room/judge/out/J2_K4.json へ Write: {"1": {"verdict": "single", "crop": "good"}, "2": ...}（全項目、キーは no の文字列、正しい JSON）
終わったら「done」とだけ返答してください。
