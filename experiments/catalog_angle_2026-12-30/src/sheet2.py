"""追加分の一覧画像：s3・s4＝絞った追加写真（並びを変えて2組）、s5＝1回目で判定が割れた写真の3人目"""
import json, random; from PIL import Image, ImageDraw, ImageFont; from multiprocessing import Pool
C, R, S = 9, 7, 176; F = ImageFont.load_default(20)
Q = json.load(open("/a/out/pick2.json")); new = sorted(k for k, q in Q.items() if sum(q[2:5]) > .1); L = {}
for s in (1, 2):
    for n, ids in json.load(open(f"/a/out/sheets_{s}.json")).items():
        for k, a in zip(ids, json.load(open(f"/a/out/labels/{n}.json"))): L.setdefault(k, []).append(a[0])
split = sorted(k for k, (a, b) in L.items() if a != b); J = []
for s, ids in ((3, new), (4, new), (5, split)):
    ids = ids[:]; random.Random(s).shuffle(ids); M = {f"s{s}_{n // (C * R):02d}": ids[n:n + C * R] for n in range(0, len(ids), C * R)}; json.dump(M, open(f"/a/out/sheets_{s}.json", "w")); J += M.items(); print(s, len(ids), "枚", len(M), "一覧")
def draw(j):
    n, b = j; im = Image.new("RGB", (C * S, R * S), "#777"); d = ImageDraw.Draw(im)
    for i, k in enumerate(b):
        t = Image.open(f"/a/img/{k}.jpg").convert("RGB"); t.thumbnail((S - 6, S - 6)); x, y = i % C * S + 3, i // C * S + 3; im.paste(t, (x + (S - 6 - t.width) // 2, y + (S - 6 - t.height) // 2)); d.rectangle((x, y, x + 28, y + 22), fill="black"); d.text((x + 3, y), str(i + 1), fill="yellow", font=F)
    im.save(f"/a/out/sheets/{n}.png")
with Pool(6) as p: p.map(draw, J)
