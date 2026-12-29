"""対照実験：正面・斜め前・斜め後ろ・背面の4枚に、5枚目としてポーズ写真を1枚足す。足す向きだけを変え、同じ問題で比べる"""
import sys; from angle import *
import pickle
def one(seed):
    rng = np.random.default_rng(2 * 10 ** 6 + seed); base = np.full((NK, 4), -1); ex = np.full((NK, 5), -1)
    for k in range(NK):
        for j, a in enumerate((0, 1, 3, 4)):
            for b in near(a):
                p = pick(rng, k, b, base[k])
                if p >= 0: base[k, j] = p; break
        for a in A5:
            c = [i for i in by[k, a] if not head[i] and i not in base[k]]
            if c: ex[k, a] = rng.choice(c)
    ok = np.array([(ex[k] >= 0).all() and k in full for k in range(NK)]); q = queries(np.concatenate([base, ex], 1)); q = q[ok[kid[q]]]; out = {}
    if not len(q): return q, out
    # 足す写真が無い製品には、手持ちのポーズ写真で一番近い向きを入れる（相手の条件を揃える）
    for k in range(NK):
        for a in A5:
            if ex[k, a] < 0:
                c = [ex[k, b] for b in near(a) if ex[k, b] >= 0]; ex[k, a] = c[0] if c else base[k, 0]
    for key, S in SIM.items():
        s = S[q][:, np.where(base < 0, 0, base)]; s[:, base < 0] = -9; e = S[q][:, ex]
        for nm, m in [("4枚", s.max(2))] + [("+" + O[a], np.maximum(s.max(2), e[:, :, a])) for a in A5] + [("4枚平均", s.mean(2))] + [("平均+" + O[a], (s.sum(2) + e[:, :, a]) / 5) for a in A5]:
            t = m[np.arange(len(q)), kid[q]]; out[key + (nm,)] = (m > t[:, None]).sum(1) == 0
    return q, out
if __name__ == "__main__":
    from multiprocessing import Pool
    acc = {}; cnt = np.zeros((NK, 5))
    with Pool(8) as po:
        for q, out in po.imap_unordered(one, range(R)):
            if len(q): np.add.at(cnt, (kid[q], ang[q]), 1)
            for c, v in out.items(): np.add.at(acc.setdefault(c, np.zeros((NK, 5))), (kid[q], ang[q]), v)
    use = np.where(cnt.sum(1) > 0)[0]; rng = np.random.default_rng(1); BS = [np.bincount(rng.choice(use, len(use)), minlength=NK) for _ in range(2000)]; one1 = np.zeros(NK); one1[use] = 1; print("製品", len(use), "向き別の製品", (cnt > 0).sum(0), "問題（平均）", (cnt / R).sum(0).round(1)); J = {}
    def val(p, w): m = (cnt > 0) * w[:, None]; return ((p * m).sum(0) / np.maximum(m.sum(0), 1e-9)).mean()
    for (m, q, nm), a in acc.items():
        p = np.divide(a, cnt, out=np.zeros_like(a), where=cnt > 0); b = acc[m, q, "4枚平均" if "平均" in nm else "4枚"]; pb = np.divide(b, cnt, out=np.zeros_like(b), where=cnt > 0); d = np.percentile([val(p, w) - val(pb, w) for w in BS], [2.5, 97.5]) * 100; J[f"{m}/{q}/{nm}"] = [round(100 * val(p, one1), 1), round(100 * (val(p, one1) - val(pb, one1)), 1), *np.round(d, 1).tolist()]; print(m, q, nm, J[f"{m}/{q}/{nm}"])
    json.dump(J, open("/a/out/fifth.json", "w"), ensure_ascii=False)
