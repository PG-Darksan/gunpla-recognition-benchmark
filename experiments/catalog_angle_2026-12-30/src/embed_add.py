import sys, os, json, time, numpy as np, torch; sys.path.insert(0, "/a/src"); import vit, wild
from PIL import Image, ImageOps
part, of = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(4); done = {str(k) for q in (0, 1) for k in np.load(f"/a/out/emb_{q}.npz")["keys"]}
N = dict(siglip=vit.Siglip("/a/model/siglip2_b224"), dino=vit.Dino("/a/model/dinov2_base")); K = sorted(k for k in json.load(open("/a/out/use.json")) if k not in done)[part::of]; O = {f"{n}_{k}": [] for n in N for k in ("clean", "flip", "wild")}; t = time.time()
for i in range(0, len(K), 32):
    A = [Image.open(f"/a/img/{k}.jpg").convert("RGB") for k in K[i:i + 32]]; S = dict(clean=A, flip=[ImageOps.mirror(m) for m in A], wild=[wild.wild(m.copy(), k) for m, k in zip(A, K[i:i + 32])])
    for n, net in N.items():
        for s, v in S.items(): O[f"{n}_{s}"].append(vit.embed(net, v, bf=True))
    if i % 160 == 0: print(i, len(K), round(time.time() - t), "秒", flush=True)
np.savez(f"/a/out/emb_{part + 2}.npz", keys=K, **{k: np.concatenate(v).astype(np.float32) for k, v in O.items()}); print("完了", flush=True)
