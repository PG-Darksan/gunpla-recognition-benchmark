"""問題の写真だけ、背景を白に戻した物（cutcrop）と、本体の周りで切った物（crop）の埋め込み"""
import sys, json, numpy as np, torch; sys.path.insert(0, "/a/src"); import vit, wild
from PIL import Image
part, of = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(4); U = json.load(open("/a/out/use.json")); K = sorted(k for k, v in U.items() if not v["head"])[part::of]
N = dict(siglip=vit.Siglip("/a/model/siglip2_b224"), dino=vit.Dino("/a/model/dinov2_base")); O = {f"{n}_{s}": [] for n in N for s in ("crop", "cutcrop")}
for i in range(0, len(K), 32):
    A = [Image.open(f"/a/img/{k}.jpg").convert("RGB") for k in K[i:i + 32]]
    for s in ("crop", "cutcrop"):
        v = [wild.wild(m.copy(), k, s) for m, k in zip(A, K[i:i + 32])]
        for n, net in N.items(): O[f"{n}_{s}"].append(vit.embed(net, v, bf=True))
    if i % 160 == 0: print(i, len(K), flush=True)
np.savez(f"/a/out/bg_{part}.npz", keys=K, **{k: np.concatenate(v).astype(np.float32) for k, v in O.items()}); print("完了", flush=True)
