"""カタログの角度・枚数と正解率。
1回の抽選＝製品ごとに各向き1枚を選ぶ（始めの向き違いの組を優先、無ければポーズ写真）。問題＝その抽選で使わなかった組のポーズ写真。
同じ抽選の中で角度の組み合わせ31通りを全部測るので、組み合わせどうしは同じ問題・同じ写真で比べられる。"""
import json, sys, itertools, collections, numpy as np
U = json.load(open("/a/out/use.json")); O = "fdsrb"; A5 = range(5); R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
zs = [np.load(p) for p in json.load(open("/a/out/emb_files.json"))]; idx = {}; E = collections.defaultdict(list)
for z in zs:
    for k in z["keys"]: idx[str(k)] = len(idx)
    for n in z.files:
        if n != "keys": E[n].append(z[n])
E = {n: np.concatenate(v) for n, v in E.items()}; E = {n: v / np.linalg.norm(v, axis=1, keepdims=True) for n, v in E.items()}
K = [k for k in idx if k in U and U[k]["ang"]]; I = np.array([idx[k] for k in K]); kits = sorted({k[:4] for k in K}); kid = np.array([kits.index(k[:4]) for k in K]); ang = np.array([O.index(U[k]["ang"]) for k in K]); head = np.array([U[k]["head"] for k in K]); num = np.array([int(k[5:]) for k in K]); high = np.array([U[k]["h"] == 2 for k in K])
import zlib
gr = np.array([zlib.crc32((U[k]["kit"] + "|" + U[k]["group"] if U[k]["group"] else k + "|単独").encode()) for k in K]); NK = len(kits)
by = {(k, a): np.where((kid == k) & (ang == a))[0] for k in range(NK) for a in A5}
SIM = {(m, q): E[f"{m}_{q}"][I] @ E[f"{m}_clean"][I].T for m in ("siglip", "dino") for q in ("clean", "wild")}
SIMF = {(m, q): E[f"{m}_{q}"][I] @ E[f"{m}_flip"][I].T for m in ("siglip", "dino") for q in ("clean", "wild")}
import os
if os.path.exists("/a/out/bg_1.npz") and not os.environ.get("NOBG"):  # 本体の周りで切った物（crop）・背景も消した物（cutcrop）。問題の側だけ
    zz = [np.load(f"/a/out/bg_{p}.npz") for p in (0, 1)]; bk = {str(k): i for i, k in enumerate(k for z in zz for k in z["keys"])}
    for m in ("siglip", "dino"):
        for s in ("crop", "cutcrop"):
            v = np.concatenate([z[f"{m}_{s}"] for z in zz]); v /= np.linalg.norm(v, axis=1, keepdims=True); f = np.zeros((len(K), v.shape[1]), np.float32)
            for i, k in enumerate(K):
                if not head[i]: f[i] = v[bk[k]]
            SIM[m, s] = f @ E[f"{m}_clean"][I].T
CC = {m: E[f"{m}_clean"][I] @ E[f"{m}_clean"][I].T for m in ("siglip", "dino")}
def hub(m, cat):
    """カタログの写真ごとの「誰とでも似る度合い」＝他の製品のカタログ写真との類似度の平均と標準偏差（問題は使わない）"""
    f = cat.ravel(); ok = f >= 0; j = np.where(ok, f, 0); C = CC[m][j][:, j[ok]]; own = kid[j][:, None] == kid[j[ok]][None]; C = np.where(own, np.nan, C); return np.nanmean(C, 1).reshape(cat.shape), np.nanstd(C, 1).reshape(cat.shape)
def pick(rng, k, a, used=()):
    c = [i for i in by[k, a] if i not in used]; h = [i for i in c if head[i]]; c = h or c; return int(rng.choice(c)) if c else -1
def near(a): return sorted(A5, key=lambda b: (abs(a - b), b))
full = [k for k in range(NK) if all(len(by[k, a]) for a in A5)]
SUB = [c for n in range(1, 6) for c in itertools.combinations(A5, n)]
def queries(cat):
    """cat に使った写真と、同じ組・隣の番号のポーズ写真を除いた問題"""
    bad = set(cat.ravel().tolist()) - {-1}; g = {gr[i] for i in bad}; nb = {(kid[i], num[i] + d) for i in bad if not head[i] for d in (-2, -1, 1, 2)}
    return np.array([i for i in range(len(K)) if not head[i] and i not in bad and gr[i] not in g and (kid[i], num[i]) not in nb])
if __name__ == "__main__":
    from multiprocessing import Pool
    FULL = np.array([k in full for k in range(NK)]); print("写真", len(K), "製品", NK, "5方向そろう製品", len(full), collections.Counter(O[a] for a in ang), flush=True)
    def one(seed):
        rng = np.random.default_rng(seed); cat = np.full((NK, 5), -1)
        for k in range(NK):
            for a in A5:
                for b in near(a):
                    p = pick(rng, k, b, cat[k]);
                    if p >= 0: cat[k, a] = p; break
        q = queries(cat); q = q[FULL[kid[q]]]; out = {}
        for key, S in SIM.items():
            s = S[q][:, np.where(cat < 0, 0, cat)]; s[:, cat < 0] = -9
            sf = SIMF.get(key, SIM[key])[q][:, np.where(cat < 0, 0, cat)]; sf[:, cat < 0] = -9
            mu, sd = hub(key[0], cat); sz = np.where(cat[None] < 0, -99, (s - mu) / sd)
            for fl, v in ((0, s), (1, np.maximum(s, sf)), ("norm", sz)):
                for c in SUB:
                    m = v[:, :, list(c)].max(2); t = m[np.arange(len(q)), kid[q]]; rk = (m > t[:, None]).sum(1); out[key + (fl, c)] = rk
                    if fl == 0 and len(c) > 1:
                        m = v[:, :, list(c)].mean(2); t = m[np.arange(len(q)), kid[q]]; out[key + ("mean", c)] = (m > t[:, None]).sum(1)
            for G in (10, 25, 50, NK):
                # 製品数を減らした時：問題の製品＋無作為の G-1 製品
                key2 = key + ("G", G); z = np.zeros((3, len(q)))
                for a, c in enumerate(((0,), (0, 1), (0, 1, 3, 4))):
                    m = s[:, :, list(c)].max(2); t = m[np.arange(len(q)), kid[q]]; w = (m > t[:, None]).sum(1); rest = NK - 1
                    # 自分より似ている製品が w 個有る時、無作為の G-1 個に1つも入らない確率（超幾何）
                    pr = np.ones(len(q)); 
                    for i in range(G - 1): pr *= np.clip((rest - w - i) / (rest - i), 0, 1)
                    z[a] = pr
                out[key2] = z
        return q, out
    # 製品×問題の向きごとに、当たり・top5・数を貯める
    acc = {}; cnt = np.zeros((NK, 5))
    with Pool(8) as po:
        for q, out in po.imap_unordered(one, range(R)):
            np.add.at(cnt, (kid[q], ang[q]), 1)
            for c, rk in out.items():
                if c[2] == "G":
                    a = acc.setdefault(c, np.zeros((3, NK, 5))); [np.add.at(a[i], (kid[q], ang[q]), rk[i]) for i in range(3)]; continue
                a = acc.setdefault(c, np.zeros((2, NK, 5))); np.add.at(a[0], (kid[q], ang[q]), rk == 0); np.add.at(a[1], (kid[q], ang[q]), rk < 5)
    import pickle; pickle.dump(dict(acc=acc, cnt=cnt / R, R=R, kits=kits, full=full, n=len(K)), open("/a/out/angle.pkl", "wb")); print("抽選", R, "問題の枚数（平均）", (cnt / R).sum(0).round(1), "製品", (cnt > 0).sum(0))
