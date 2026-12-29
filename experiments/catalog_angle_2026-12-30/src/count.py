"""枚数と正解率。ポーズの組を半分に分け、片方を問題、残り＋始めの組をカタログの候補にする。並べ方ごとに1枚ずつ足していく。
散らす＝正面→背面→斜め後ろ→斜め前 と向きを変えながら（一巡したら別の写真で2巡目。横は使わない）／正面寄りだけ＝正面と斜め前だけ／無作為。
問題にするのは、その抽選でどの並べ方でも NMAX 枚揃う製品だけ（途中で写真が尽きて頭打ちに見えるのを防ぐ）。カタログの相手も同じ条件の製品だけにし、全員が同じ枚数で競う"""
import sys; sys.argv = [sys.argv[0]] + sys.argv[1:]; from angle import *
NMAX = int(sys.argv[2]); ORDER = [0, 4, 3, 1]
def seq(rng, c, how):
    c = list(rng.permutation(c)); 
    if how == "rand": return c[:NMAX]
    q = {a: [i for i in c if ang[i] == a] for a in A5}; o = []
    for a in q: q[a].sort(key=lambda i: not head[i])
    od = ORDER if how == "spread" else [0, 1]
    while len(o) < NMAX and any(q[a] for a in od):
        for a in od:
            if q[a] and len(o) < NMAX: o.append(q[a].pop(0))
    return o
HOW = ("spread", "front", "rand")
def one(seed):
    rng = np.random.default_rng(10 ** 6 + seed); cat = {h: np.full((NK, NMAX), -1) for h in HOW}; qs = []
    for k in range(NK):
        m = np.where(kid == k)[0]; g = rng.permutation(np.unique(gr[m[~head[m]]])); qg = set(g[: (len(g) + 1) // 2]); qi = [i for i in m if not head[i] and gr[i] in qg]; nb = {num[i] + d for i in qi for d in (-1, 0, 1)}; c = [i for i in m if head[i] or (gr[i] not in qg and num[i] not in nb)]; qs += qi
        for h in HOW: s = seq(rng, c, h); cat[h][k, :len(s)] = s
    ns = {h: (cat[h] >= 0).sum(1) for h in HOW}; ok = np.all([ns[h] >= NMAX for h in HOW], 0); q = np.array([i for i in qs if ok[kid[i]]], int); out = {}
    out['n'] = int(ok.sum())
    if not len(q): return q, ns, out
    for key, S in SIM.items():
        for h in HOW:
            c = cat[h]; s = S[q][:, np.where(c < 0, 0, c)]; s[:, c < 0] = -9; s[:, ~ok] = -99; s = np.maximum.accumulate(s, axis=2); t = s[np.arange(len(q)), kid[q]]; out[key + (h,)] = np.stack([(s > t[:, None, :]).sum(1) == 0, (s > t[:, None, :]).sum(1) < 5]).astype(np.int8)
    return q, ns, out
if __name__ == "__main__":
    from multiprocessing import Pool; import pickle
    NG_ = []; acc = {}; cnt = np.zeros((NK, 5)); NS = {h: np.zeros(NK) for h in HOW}
    with Pool(8) as po:
        for q, ns, out in po.imap_unordered(one, range(R)):
            np.add.at(cnt, (kid[q], ang[q]), 1)
            for h in HOW: NS[h] += ns[h] / R
            NG_.append(out.pop('n'))
            for c, v in out.items():
                a = acc.setdefault(c, np.zeros((2, NK, 5, NMAX)))
                for t in (0, 1): np.add.at(a[t], (kid[q], ang[q]), v[t])
    pickle.dump(dict(acc=acc, cnt=cnt, NS=NS, R=R, kits=kits, gallery=NG_), open(f"/a/out/count{NMAX}.pkl", "wb"))
    print("NMAX", NMAX, "競う製品数（平均）", np.mean(NG_).round(1), "製品", (cnt.sum(1) > 0).sum(), "向き別", (cnt > 0).sum(0), "問題（平均）", (cnt / R).sum(0).round(1))
    for key, a in acc.items():
        p = np.divide(a[0], cnt[..., None], out=np.zeros_like(a[0]), where=cnt[..., None] > 0); r = p.sum(0) / (cnt > 0).sum(0)[:, None]; print(key, "5方向の平均", (100 * r.mean(0)).round(1), "前から", (100 * r[:2].mean(0)).round(1))
    use = np.where(cnt.sum(1) > 0)[0]; rng = np.random.default_rng(1); BS = [np.bincount(rng.choice(use, len(use)), minlength=NK) for _ in range(1000)]
    for m, q in SIM:
        p = {h: np.divide(acc[m, q, h][0], cnt[..., None], out=np.zeros((NK, 5, NMAX)), where=cnt[..., None] > 0) for h in HOW}
        def val(x, w, A=slice(None)): u = (cnt > 0) * w[:, None]; return 100 * ((x * u[..., None]).sum(0) / np.maximum(u.sum(0), 1e-9)[:, None])[A].mean(0)
        for nm, A in (("5方向", slice(None)), ("前から", slice(0, 2)), ("後ろから", slice(3, 5))):
            d = np.array([val(p["spread"], w, A) - val(p["front"], w, A) for w in BS]); o = np.ones(NK); print(m, q, nm, "散らす−正面だけ", [f"{x:+.1f}({a:+.1f}〜{b:+.1f})" for x, a, b in zip(val(p["spread"], o, A) - val(p["front"], o, A), *np.percentile(d, [2.5, 97.5], 0))], "散らす", val(p["spread"], o, A).round(1), "正面だけ", val(p["front"], o, A).round(1))
    print({h: (np.percentile(NS[h], [10, 50, 90])).round(1) for h in HOW})
