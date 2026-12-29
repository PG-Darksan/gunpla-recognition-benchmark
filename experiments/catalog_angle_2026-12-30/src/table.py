import pickle, numpy as np
D = pickle.load(open("/a/out/angle.pkl", "rb")); acc, cnt, R = D["acc"], D["cnt"], D["R"]; O = "fdsrb"; NM = dict(f="正面", d="斜め前", s="横", r="斜め後ろ", b="背面")
def rate(k, w=None, t=0):
    """向きごとの正解率（製品を同じ重みで平均）と、5方向の平均"""
    w = np.ones(cnt.shape[0]) if w is None else w; a = acc[k][t]; c = cnt * R; p = np.divide(a, c, out=np.zeros_like(a), where=c > 0); m = (c > 0) * w[:, None]; r = (p * m).sum(0) / m.sum(0); return r, r.mean()
if __name__ == "__main__":
    for m in ("siglip", "dino"):
        for q in ("clean", "wild"):
            print("==", m, q); ks = sorted({k[3] for k in acc if k[:3] == (m, q, 0)}, key=lambda c: (len(c), -rate((m, q, 0, c))[1]))
            for c in ks:
                r, a = rate((m, q, 0, c)); f = rate((m, q, 1, c))[1]; me = rate((m, q, "mean", c))[1] if len(c) > 1 else a; t5 = rate((m, q, 0, c), t=1)[1]
                print("".join(O[i] for i in c).ljust(6), "平均%.1f" % (100 * a), " 向き別", " ".join("%5.1f" % (100 * x) for x in r), "| 反転あり %.1f 平均で比べる %.1f 補正 %.1f 5位以内 %.1f" % (100 * f, 100 * me, 100 * rate((m, q, "norm", c))[1], 100 * t5))
            for G in (10, 25, 50, cnt.shape[0]): print("  製品数", G, "f / fd / fdrb", " ".join("%.1f" % (100 * rate((m, q, "G", G), t=i)[1]) for i in range(3)))
