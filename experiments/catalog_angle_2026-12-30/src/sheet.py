"""向きを付ける為の一覧画像（9×7枚、番号付き）。並びは種ごとに変える"""
import sys, json, random; from PIL import Image, ImageDraw, ImageFont
seed = int(sys.argv[1]); P = json.load(open("/a/out/photos.json")); ids = [f"{p['kit']}_{p['i']:03d}" for p in P]; random.Random(seed).shuffle(ids) ; C, R, S = 9, 7, 176; F = ImageFont.load_default(20); M = {}
for n in range(0, len(ids), C * R):
    im = Image.new("RGB", (C * S, R * S), "#777"); d = ImageDraw.Draw(im); b = ids[n:n + C * R]; M[f"s{seed}_{n // (C * R):02d}"] = b
    for i, k in enumerate(b):
        t = Image.open(f"/a/img/{k}.jpg").convert("RGB"); t.thumbnail((S - 6, S - 6)); x, y = i % C * S + 3, i // C * S + 3; im.paste(t, (x + (S - 6 - t.width) // 2, y + (S - 6 - t.height) // 2)); d.rectangle((x, y, x + 28, y + 22), fill="black"); d.text((x + 3, y), str(i + 1), fill="yellow", font=F)
    im.save(f"/a/out/sheets/s{seed}_{n // (C * R):02d}.png")
json.dump(M, open(f"/a/out/sheets_{seed}.json", "w")); print(len(M), "枚")
