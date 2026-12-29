"""全部の判定を合わせる → out/use.json。1回目：2組＋割れた物だけ3人目（2票以上で決定）。追加分：2組の一致だけ"""
import json, collections, glob
L = collections.defaultdict(list)
for s in (1, 2, 5, 3, 4):
    for n, ids in json.load(open(f"out/sheets_{s}.json")).items():
        v = json.load(open(f"out/labels/{n}.json")); assert len(v) == len(ids), n; assert all(a[0] in "fdsrbx" for a in v), n
        for k, a in zip(ids, v): L[k].append(a)
P = {f"{p['kit']}_{p['i']:03d}": p for f in ("photos", "photos2") for p in json.load(open(f"out/{f}.json"))}; O = "fdsrb"; U = {}; C = collections.Counter()
for k, v in L.items():
    c = collections.Counter(a[0] for a in v); a, n = c.most_common(1)[0]
    if n < 2: C["決まらない"] += 1; continue
    if a == "x": C["使えない"] += 1; continue
    w = [z for z in v if z[0] == a]; h = sum("h" in z for z in w); U[k] = dict(ang=a, votes=v, h=2 if h * 2 > len(w) else 0, l=2 if sum("l" in z for z in w) * 2 > len(w) else 0, head=P[k]["head"], group=P[k]["group"], kit=P[k]["kit"]); C["使える"] += 1
json.dump(U, open("out/use.json", "w"), ensure_ascii=False); print(C)
for a in O: print(a, "始めの組", sum(v["ang"] == a and v["head"] for v in U.values()), "ポーズ", sum(v["ang"] == a and not v["head"] for v in U.values()), "製品", len({v["kit"] for v in U.values() if v["ang"] == a}), "ポーズに有る製品", len({v["kit"] for v in U.values() if v["ang"] == a and not v["head"]}))
S = collections.defaultdict(set); [S[v["kit"]].add(v["ang"]) for v in U.values()]; print("5方向そろう製品", sum(len(s) == 5 for s in S.values()))
