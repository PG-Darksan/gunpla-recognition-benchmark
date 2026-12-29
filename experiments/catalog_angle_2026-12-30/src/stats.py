"""角度の組み合わせの差の95%区間（製品を単位に再標本化）と、選び過ぎの確認（製品を半分に分け、片方で選んで他方で測る）"""
import json, pickle, numpy as np
from table import acc, cnt, R, O, NM, D
c = cnt * R; W5 = np.ones(5) / 5; FR = np.array([.5, .5, 0, 0, 0]); full = D["full"]; NK = len(cnt); rng = np.random.default_rng(1); BS = [np.bincount(rng.choice(full, len(full)), minlength=NK).astype(float) for _ in range(2000)]
def P(k, t=0): return np.divide(acc[k][t], c, out=np.zeros_like(c), where=c > 0)
def val(p, w, W): m = (c > 0) * w[:, None]; r = (p * m).sum(0) / np.maximum(m.sum(0), 1e-9); return (r * W).sum()
def ci(f): v = np.array([f(w) for w in BS]); return [round(100 * float(x), 1) for x in np.percentile(v, [2.5, 97.5])]
one = np.zeros(NK); one[full] = 1; J = {}
def S(s): return tuple(sorted(O.index(x) for x in s))
for m in ("siglip", "dino"):
    for q in ("clean", "wild"):
        for nm, W in (("5方向", W5), ("前から", FR)):
            subs = sorted({k[3] for k in acc if k[:3] == (m, q, 0)}, key=lambda s: (len(s), s)); p = {s: P((m, q, 0, s)) for s in subs}; r = {s: val(p[s], one, W) for s in subs}; best = {}
            for n in range(1, 6):
                b = max((s for s in subs if len(s) == n), key=r.get); best[n] = b; cv = []
                for h in range(200):
                    g = rng.permutation(full); w1 = np.zeros(NK); w2 = np.zeros(NK); w1[g[::2]] = 1; w2[g[1::2]] = 1; bb = max((s for s in subs if len(s) == n), key=lambda s: val(p[s], w1, W)); cv.append((val(p[bb], w2, W), bb))
                pop = {}; [pop.__setitem__(x, pop.get(x, 0) + 1) for _, x in cv]; top = sorted(pop.items(), key=lambda z: -z[1])[:3]; prev = best.get(n - 1)
                J[f"{m}/{q}/{nm}/{n}"] = d = dict(best="".join(O[i] for i in b), rate=round(100 * r[b], 1), ci=ci(lambda w: val(p[b], w, W)), cv=round(100 * float(np.mean([x for x, _ in cv])), 1), chosen={"".join(O[i] for i in s): v / 200 for s, v in top}, gain=None if prev is None else [round(100 * (r[b] - r[prev]), 1), ci(lambda w: val(p[b], w, W) - val(p[prev], w, W))])
                print(m, q, nm, n, "枚 最良", d["best"], d["rate"], d["ci"], "分けて確認", d["cv"], d["chosen"], "1枚前との差", d["gain"], flush=True)
json.dump(J, open("/a/out/stats.json", "w"), ensure_ascii=False)
