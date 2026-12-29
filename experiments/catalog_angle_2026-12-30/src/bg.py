"""背景の扱いごとの正解率：同じ抽選・同じ問題で、カタログ1枚（正面）と4枚（正面・斜め前・斜め後ろ・背面）を比べる"""
import sys; from angle import *
import pickle
SETS = {"f": (0,), "fdrb": (0, 1, 3, 4), "fdsrb": (0, 1, 2, 3, 4)}; FULL = np.array([k in full for k in range(NK)])
def one(seed):
    rng = np.random.default_rng(seed); cat = np.full((NK, 5), -1)
    for k in range(NK):
        for a in A5:
            for b in near(a):
                p = pick(rng, k, b, cat[k])
                if p >= 0: cat[k, a] = p; break
    q = queries(cat); q = q[FULL[kid[q]]]; out = {}
    for key, S in SIM.items():
        s = S[q][:, np.where(cat < 0, 0, cat)]; s[:, cat < 0] = -9
        for n, c in SETS.items():
            for how in ("max", "mean"):
                m = s[:, :, list(c)]; m = m.max(2) if how == "max" else m.mean(2); t = m[np.arange(len(q)), kid[q]]; r = (m > t[:, None]).sum(1); out[key + (n, how)] = r == 0; out[key + (n, how, 5)] = r < 5
    return q, out
if __name__ == "__main__":
    from multiprocessing import Pool
    acc = {}; cnt = np.zeros((NK, 5))
    with Pool(8) as po:
        for q, out in po.imap_unordered(one, range(R)):
            np.add.at(cnt, (kid[q], ang[q]), 1)
            for c, v in out.items(): np.add.at(acc.setdefault(c, np.zeros((NK, 5))), (kid[q], ang[q]), v)
    rng = np.random.default_rng(1); BS = [np.bincount(rng.choice(full, len(full)), minlength=NK) for _ in range(2000)]; o1 = np.zeros(NK); o1[full] = 1; J = {}
    P = {c: np.divide(a, cnt, out=np.zeros_like(a), where=cnt > 0) for c, a in acc.items()}
    def val(p, w): m = (cnt > 0) * w[:, None]; return 100 * ((p * m).sum(0) / np.maximum(m.sum(0), 1e-9)).mean()
    for c, p in P.items():
        g = val(p, o1) - val(P[c[:2] + ("f",) + c[3:]], o1); ci = np.percentile([val(p, w) - val(P[c[:2] + ("f",) + c[3:]], w) for w in BS], [2.5, 97.5]); ab = np.percentile([val(p, w) for w in BS], [2.5, 97.5]); J["/".join(map(str, c))] = [round(float(x), 1) for x in (val(p, o1), *ab, g, *ci)]
        if len(c) == 4: print(*c, J["/".join(map(str, c))], "5位以内", round(val(P[c + (5,)], o1), 1))
    for m, q in SIM:  # 平均で比べる−最大で比べる
        for s in ("fdrb", "fdsrb"): x, y = P[m, q, s, "mean"], P[m, q, s, "max"]; d = [val(x, w) - val(y, w) for w in BS]; J[f"{m}/{q}/{s}/mean-max"] = [round(float(v), 1) for v in (val(x, o1) - val(y, o1), *np.percentile(d, [2.5, 97.5]))]; print(m, q, s, "平均−最大", J[f"{m}/{q}/{s}/mean-max"])
    json.dump(J, open("/a/out/bg.json", "w"), ensure_ascii=False)
