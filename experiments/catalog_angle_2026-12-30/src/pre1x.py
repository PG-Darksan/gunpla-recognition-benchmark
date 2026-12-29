"""1回目で「使えない」とされた写真の DINOv2 埋め込み（追加写真を絞る簡易判定の学習用）"""
import sys, json, numpy as np, torch; sys.path.insert(0, "/a/src"); import vit
from PIL import Image
part, of = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(4); net = vit.Dino("/a/model/dinov2_base")
U = json.load(open("/a/out/use.json")); K = sorted(k for k in (f"{p['kit']}_{p['i']:03d}" for p in json.load(open("/a/out/photos.json"))) if k not in U)[part::of]; O = []
for i in range(0, len(K), 32): O.append(vit.embed(net, [Image.open(f"/a/img/{k}.jpg").convert("RGB") for k in K[i:i + 32]], bf=True))
np.savez(f"/a/out/pre1x_{part}.npz", keys=K, dino_clean=np.concatenate(O).astype(np.float32)); print("完了", len(K))
