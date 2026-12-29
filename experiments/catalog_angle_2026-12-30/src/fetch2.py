"""1製品28枚まで：始めの向き違いの組＋いろいろなポーズ。部品・箱・比較・骨組みなどは題名で除く"""
import json, re, os, time, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
M = json.load(open("../pdf-linker-gpu/hp/scripts/dataset_manifest_raw.json"))["catalog"]
NG = ["比較", "並べ", "一緒", "並ん", "タバコ", "サイズ", "手首", "ランナー", "シール", "説明書", "パッケージ", "箱", "付属品", "ポリキャップ", "フレーム", "コックピット", "パイロット", "旧版", "前作", "集合", "集結", "アップ", "外装", "脱着", "分解", "内部", "ディテール", "裏", "変形", "デカール", "部品", "パーツ", "ノズル", "武装構成", "関節", "組み換え", "塗装"]
P = []
for e in M:
    ph = e["photos"]; ok = [i for i, p in enumerate(ph) if not any(k in p["caption"] for k in NG)]
    head = [i for i in ok if 1 <= i <= 11][:9]; g = collections.defaultdict(list)
    for i in ok:
        if i not in head: g[re.sub(r"\s*\(\d+/\d+\)", "", ph[i]["caption"]) or f"_{i}"].append(i)
    pose = []; k = 0
    while len(pose) < 28 - len(head) and any(len(v) > k for v in g.values()):
        for v in g.values():
            if len(v) > k and len(pose) < 28 - len(head): pose.append(v[k])
        k += 1
    for i in sorted(head + pose): P.append(dict(kit=e["id"], i=i, url=ph[i]["url"], cap=ph[i]["caption"], head=i in head, group=re.sub(r"\s*\(\d+/\d+\)", "", ph[i]["caption"])))
Q = {(p["kit"], p["i"]) for p in P}; P2 = []
for e in M:
    for i, p in enumerate(e["photos"]):
        if (e["id"], i) not in Q and not any(k in p["caption"] for k in NG): P2.append(dict(kit=e["id"], i=i, url=p["url"], cap=p["caption"], head=False, group=re.sub(r"\s*\(\d+/\d+\)", "", p["caption"])))
P = P2; json.dump(P, open("out/photos2.json", "w"), ensure_ascii=False); print(len(P), "枚", len({p["kit"] for p in P}), "製品", flush=True)
def get(p):
    f = f"img/{p['kit']}_{p['i']:03d}.jpg"
    if os.path.exists(f): return 1
    for a in range(4):
        try:
            d = urllib.request.urlopen(urllib.request.Request(p["url"], headers={"User-Agent": "Mozilla/5.0"}), timeout=30).read()
            open(f + ".tmp", "wb").write(d); os.replace(f + ".tmp", f); return 1
        except Exception as x: time.sleep(2 * (a + 1))
    print("失敗", p["url"], flush=True); return 0
t = time.time(); n = 0
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, P):
        n += r
        if n % 200 == 0: print(n, round(time.time() - t), "秒", flush=True)
print("完了", n, "/", len(P), flush=True)
