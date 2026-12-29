"""結果の頁を作る → hp/docs/catalog-angle/index.html。数字は全て結果のファイルから入れる"""
import sys, json, pickle, re, numpy as np; sys.path.insert(0, "/a/src")
from table import rate, O; import charts
ST = json.load(open("/a/out/stats.json")); BG = json.load(open("/a/out/bg.json")); F5 = json.load(open("/a/out/fifth.json")); C6 = pickle.load(open("/a/out/count6.pkl", "rb")); C4 = pickle.load(open("/a/out/count4.pkl", "rb"))
def t(s): return tuple(sorted(O.index(x) for x in s))
def V(m, q, s, how=0, top=0): return 100 * rate((m, q, how, t(s)), t=top)[0]
def G(m, q, s, how=0, top=0): v = V(m, q, s, how, top); return v[:2].mean(), v[2], v[3:].mean(), v.mean()
def cv(C, m, q, h, A=slice(None)): c = C["cnt"][..., None]; p = np.divide(C["acc"][m, q, h][0], c, out=np.zeros_like(C["acc"][m, q, h][0]), where=c > 0); return 100 * (p.sum(0) / (c > 0).sum(0))[A].mean(0)
def gs(m, q, i): return [100 * rate((m, q, "G", g), t=i)[1] for g in (10, 25, 50, 100)]
P = [("f", "正面"), ("fb", "＋背面"), ("frb", "＋斜め後ろ"), ("fdrb", "＋斜め前"), ("fdsrb", "＋横")]
def path(m, q): return "".join(f'<tr{" class=main" if s == "fdrb" else ""}><td>{i + 1}枚<small>{n}</small></td><td{" class=us" if s == "fdrb" else ""}><b>{g[3]:.1f}%</b></td><td>{g[0]:.1f}%</td><td>{g[1]:.1f}%</td><td>{g[2]:.1f}%</td></tr>' for i, (s, n) in enumerate(P) for g in [G(m, q, s)])
def path2(m): return "".join(f'<tr><td>{i + 1}枚<small>{n}</small></td><td>{G(m, "clean", s)[3]:.1f}%</td><td>{G(m, "wild", s)[3]:.1f}%</td></tr>' for i, (s, n) in enumerate(P))
two = {h: (cv(C4, "siglip", "clean", h, slice(0, 2))[1], cv(C4, "siglip", "clean", h, slice(3, 5))[1]) for h in ("spread", "front")}
NMB = [("clean", "白い背景", "#257de0"), ("cutcrop", "切り抜いて背景を消す", "#f47230"), ("crop", "本体の周りで切る", "#00b894"), ("wild", "部屋の写真のまま", "#f2a600")]
chart = charts.lines("bgchart", "カタログの枚数と正解率（全方向の平均）", [("", {n: (c, cv(C6, "siglip", q, "spread")) for q, n, c in NMB})], [str(i) for i in range(1, 7)])
ctab = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{v:.1f}%</td>" for v in cv(C6, "siglip", q, "spread")[[0, 1, 3, 5]]) + "</tr>" for q, n, c in NMB)
SUB = dict(clean="カタログと同じ", cutcrop="部屋の写真から", crop="部屋の写真から", wild="何もしない")
def b(q, s, h="max"): return BG[f"siglip/{q}/{s}/{h}"]
bgt = "".join(f"<tr><td>{n}<small>{SUB[q]}</small></td><td>{b(q, 'f')[0]:.1f}%</td><td>{b(q, 'fdrb')[0]:.1f}%</td><td>{BG[f'siglip/{q}/fdrb/max/5'][0]:.1f}%</td></tr>" for q, n, c in NMB)
NM = ["正面", "斜め前", "横", "斜め後ろ", "背面"]; heat = charts.heat([V("siglip", "clean", o) for o in O], NM, NM, "載せた1枚")
gal = "".join(f'<tr><td>{n}</td>' + "".join(f"<td>{v:.0f}%</td>" for v in gs("siglip", q, 2)) + "</tr>" for q, n in (("clean", "白い背景"), ("wild", "部屋の写真<wbr>のまま")))
D = dict(path=path("siglip", "clean"), chart=chart, ctab=ctab, bgt=bgt, heat=heat, gal=gal, path2=path2("dino"), css=charts.CSS, js=charts.JS, compass=charts.compass(dict(f=1, b=2, r=3, d=4), dict(f="必ず撮る", b="2枚目", r="3枚目", d="余裕が有れば4枚目", s="足すと下がった")), tf1=f"{two['front'][0]:.1f}", tf2=f"{two['front'][1]:.1f}", ts1=f"{two['spread'][0]:.1f}", ts2=f"{two['spread'][1]:.1f}")
css = re.search(r"<style>(.*?)</style>", open("/hp/docs/pdf-linker-gpu/index.html").read(), re.S)[1]; h = open("/a/src/page.html").read().replace("{{basecss}}", css)
for k, v in D.items(): h = h.replace("{{" + k + "}}", v)
assert "{{" not in h, re.findall(r"\{\{.*?\}\}", h)
import os; os.makedirs("/hp/docs/catalog-angle", exist_ok=True); open("/hp/docs/catalog-angle/index.html", "w").write(h); print(len(h)); print("4枚と1枚の差", {q: b(q, "fdrb")[3:] for q, _, _ in NMB}); print({q: [b(q, s, "mean")[0] for s in ("fdrb", "fdsrb")] for q, _, _ in NMB})
