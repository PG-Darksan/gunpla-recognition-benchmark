"""SigLIP 2（B/16・224）と DINOv2（B/14）の画像側を、重みファイルから直接計算する"""
import json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
def load(p):
    m = json.load(open(p + ".json")); b = np.memmap(p + ".bin", np.uint8, "r")
    return {k: torch.from_numpy(np.frombuffer(b[v["off"][0]:v["off"][1]].tobytes(), np.float32).reshape(v["shape"]).copy()) for k, v in m.items()}
def ln(x, w, k): return F.layer_norm(x, x.shape[-1:], w[k + ".weight"], w[k + ".bias"], 1e-6)
def li(x, w, k): return F.linear(x, w[k + ".weight"], w[k + ".bias"])
def att(q, k, v, h=12):
    B, N, D = q.shape; r = lambda t: t.view(B, -1, h, D // h).transpose(1, 2)
    return F.scaled_dot_product_attention(r(q), r(k), r(v)).transpose(1, 2).reshape(B, N, D)
class Siglip:
    size = 224
    def __init__(s, p, dev="cpu"): s.w = {k[13:]: v.to(dev) for k, v in load(p).items()}; s.dev = dev
    def pre(s, im): return torch.from_numpy(np.asarray(im.convert("RGB").resize((224, 224), Image.BILINEAR), np.float32) / 127.5 - 1).permute(2, 0, 1)
    def __call__(s, x):
        w = s.w; B, _, H, W = x.shape; p = x.unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 1, 4, 5).reshape(B, 196, 768)
        x = F.linear(p, w["embeddings.patch_embedding.weight"].flatten(1), w["embeddings.patch_embedding.bias"]) + w["embeddings.position_embedding.weight"]
        for i in range(12):
            k = f"encoder.layers.{i}."; y = ln(x, w, k + "layer_norm1"); a = k + "self_attn."; x = x + li(att(li(y, w, a + "q_proj"), li(y, w, a + "k_proj"), li(y, w, a + "v_proj")), w, a + "out_proj")
            y = ln(x, w, k + "layer_norm2"); x = x + li(F.gelu(li(y, w, k + "mlp.fc1"), approximate="tanh"), w, k + "mlp.fc2")
        x = ln(x, w, "post_layernorm"); W3 = w["head.attention.in_proj_weight"].chunk(3); b3 = w["head.attention.in_proj_bias"].chunk(3); q = w["head.probe"].expand(B, -1, -1)
        y = li(att(F.linear(q, W3[0], b3[0]), F.linear(x, W3[1], b3[1]), F.linear(x, W3[2], b3[2])), w, "head.attention.out_proj")
        y = y + li(F.gelu(li(ln(y, w, "head.layernorm"), w, "head.mlp.fc1"), approximate="tanh"), w, "head.mlp.fc2")
        return F.normalize(y[:, 0], dim=-1)
class Dino:
    size = 224; mean = np.array([.485, .456, .406], np.float32); std = np.array([.229, .224, .225], np.float32)
    def __init__(s, p, dev="cpu"):
        s.w = {k: v.to(dev) for k, v in load(p).items()}; s.dev = dev; pe = s.w["embeddings.position_embeddings"]
        g = pe[:, 1:].view(1, 37, 37, 768).permute(0, 3, 1, 2); s.pe = torch.cat([pe[:, :1], F.interpolate(g, size=(16, 16), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, 256, 768)], 1)
    def pre(s, im):
        im = im.convert("RGB"); W, H = im.size; r = 256 / min(W, H); W2, H2 = (256, int(H * 256 / W)) if W < H else (int(W * 256 / H), 256); im = im.resize((W2, H2), Image.BICUBIC); l, t = (W2 - 224) // 2, (H2 - 224) // 2
        return torch.from_numpy((np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) / 255 - s.mean) / s.std).permute(2, 0, 1)
    def __call__(s, x):
        w = s.w; B = len(x); p = x.unfold(2, 14, 14).unfold(3, 14, 14).permute(0, 2, 3, 1, 4, 5).reshape(B, 256, 588)
        x = F.linear(p, w["embeddings.patch_embeddings.projection.weight"].flatten(1), w["embeddings.patch_embeddings.projection.bias"]); x = torch.cat([w["embeddings.cls_token"].expand(B, -1, -1), x], 1) + s.pe
        for i in range(12):
            k = f"encoder.layer.{i}."; y = ln(x, w, k + "norm1"); a = k + "attention.attention."; x = x + li(att(li(y, w, a + "query"), li(y, w, a + "key"), li(y, w, a + "value")), w, k + "attention.output.dense") * w[k + "layer_scale1.lambda1"]
            y = ln(x, w, k + "norm2"); x = x + li(F.gelu(li(y, w, k + "mlp.fc1")), w, k + "mlp.fc2") * w[k + "layer_scale2.lambda1"]
        x = ln(x, w, "layernorm"); return F.normalize(.5 * F.normalize(x[:, 0], dim=-1) + .5 * F.normalize(x[:, 1:].mean(1), dim=-1), dim=-1)
@torch.no_grad()
def embed(net, ims, bs=16, bf=False):
    with torch.autocast("cpu", torch.bfloat16, enabled=bf): return torch.cat([net(torch.stack([net.pre(im) for im in ims[i:i + bs]]).to(net.dev)).float().cpu() for i in range(0, len(ims), bs)]).numpy()
