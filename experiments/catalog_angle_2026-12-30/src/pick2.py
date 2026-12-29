"""追加写真の当たり付け：f/d/s/r/b/x の6分類（標準化＋線形、製品で分けた交差検証で確かめる）"""
import json, numpy as np, torch, collections
def ld(ps): zs = [np.load(p) for p in ps]; return [k for z in zs for k in z["keys"]], np.concatenate([z["dino_clean"] for z in zs])
U = json.load(open("/a/out/use.json")); ka, A = ld([f"/a/out/emb_{p}.npz" for p in (0, 1)]); kx, X = ld([f"/a/out/pre1x_{p}.npz" for p in (0, 1)]); kn, N = ld([f"/a/out/pre2_{p}.npz" for p in (0, 1)])
O = "fdsrbx"; keep = [i for i, k in enumerate(ka) if U[k]["ang"]]; K = [ka[i] for i in keep] + kx; F = torch.tensor(np.concatenate([A[keep], X])); y = torch.tensor([O.index(U[k]["ang"]) if k in U else 5 for k in K])
F = F / F.norm(dim=1, keepdim=True); N = torch.tensor(N); N = N / N.norm(dim=1, keepdim=True); m = F.mean(0); s = F.std(0); F = (F - m) / s; N = (N - m) / s
def fit(F, y):
    W = torch.zeros(F.shape[1], 6, requires_grad=True); b = torch.zeros(6, requires_grad=True); o = torch.optim.LBFGS([W, b], max_iter=60)
    def c(): o.zero_grad(); l = torch.nn.functional.cross_entropy(F @ W + b, y) + 0.02 * (W ** 2).sum(); l.backward(); return l
    o.step(c); return W.detach(), b.detach()
kits = sorted({k[:4] for k in K}); P = torch.zeros(len(K), 6)
for f in range(5):
    te = torch.tensor([kits.index(k[:4]) % 5 == f for k in K]); W, b = fit(F[~te], y[~te]); P[te] = (F[te] @ W + b).softmax(1)
print("交差検証 正解率", (P.argmax(1) == y).float().mean().item()); back = P[:, 2:5].sum(1); isb = (y >= 2) & (y <= 4)
for t in (.05, .1, .2, .3): print(f"しきい{t}: 横・後ろの {(back[isb] > t).float().mean():.3f} を拾い、選んだ中の {isb[back > t].float().mean():.3f} が当たり")
W, b = fit(F, y); Q = (N @ W + b).softmax(1); B = Q[:, 2:5].sum(1)
for t in (.05, .1, .2, .3): print(t, "追加で選ばれる", int((B > t).sum()))
json.dump({k: [round(v, 3) for v in q.tolist()] for k, q in zip(kn, Q)}, open("/a/out/pick2.json", "w"))
