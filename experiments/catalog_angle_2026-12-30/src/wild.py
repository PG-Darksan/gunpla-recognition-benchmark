"""白い背景を部屋の写真に替え、スマホで撮った様な崩れ（傾き・大きさ・明るさ・ぼけ・圧縮）を足す"""
import glob, io, zlib, numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage as ndi
BG = None
def mask(im):
    a = np.asarray(im.convert("RGB"), np.float32); H, W = a.shape[:2]; e = max(3, W // 60)
    b = np.concatenate([a[:e].reshape(-1, 3), a[-e:].reshape(-1, 3), a[:, :e].reshape(-1, 3), a[:, -e:].reshape(-1, 3)]); med = np.median(b, 0)
    sm = ndi.uniform_filter(a, (5, 5, 1)); g = np.abs(a - sm).max(-1)
    # 背景の色むらに合わせる：縁の色を端から端へなめらかにつないだ物と比べる
    q = 6; yy, xx = np.mgrid[0:H, 0:W]; ring = np.zeros((H, W), bool); ring[q:e + q, q:-q] = ring[-e - q:-q, q:-q] = ring[q:-q, q:e + q] = ring[q:-q, -e - q:-q] = True; ring[: max(18, H // 18), int(W * .7):] = False; ring &= np.abs(a - med).max(-1) < 60
    if ring.sum() > 200:
        D = np.stack([np.ones(H * W), xx.ravel() / W, yy.ravel() / H, (xx.ravel() / W) ** 2, (yy.ravel() / H) ** 2, xx.ravel() * yy.ravel() / W / H], 1).astype(np.float32); R = ring.ravel(); A = a.reshape(-1, 3); w = np.ones(R.sum(), np.float32)
        for _ in range(3): c = np.linalg.lstsq(D[R] * w[:, None], A[R] * w[:, None], rcond=None)[0]; w = 1 / (1 + (np.abs(A[R] - D[R] @ c).max(1) / 10) ** 2)
        med = (D @ c).reshape(H, W, 3)
    near = (np.abs(a - med).max(-1) < 30) & (g < 9); near[:q] = near[-q:] = True; near[:, :q] = near[:, -q:] = True
    er = ndi.binary_erosion(near, iterations=2, border_value=1); lb, n = ndi.label(er); ids = np.unique(np.r_[lb[0], lb[-1], lb[:, 0], lb[:, -1]]); bg = np.isin(lb, ids[ids > 0]); bg = ndi.binary_dilation(bg, iterations=3) & (near | ndi.binary_dilation(bg, iterations=1))
    fg = ~bg; fg[: max(18, H // 22), int(W * .72):] &= False; lb, n = ndi.label(ndi.binary_opening(fg, iterations=1))
    if n: s = ndi.sum(fg, lb, range(1, n + 1)); fg = np.isin(lb, 1 + np.nonzero(s > .02 * s.max())[0])
    return ndi.binary_fill_holes(fg) if (ndi.binary_fill_holes(fg).sum() < 1.15 * fg.sum()) else fg
def wild(im, key, mode=None):
    """mode=None：部屋の背景／crop：背景は残し、本体の周りで切る／cutcrop：その上で背景を白に戻す（完全に切り抜けた場合）"""
    global BG
    if BG is None: BG = [Image.open(f).convert("RGB") for f in sorted(glob.glob("/a/bg/use/*.jpg"))]
    r = np.random.default_rng(zlib.crc32(key.encode())); im = im.convert("RGB"); im.thumbnail((512, 512)); m = mask(im)
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    A = Image.fromarray((ndi.gaussian_filter(m.astype(np.float32), .8) * 255).astype(np.uint8)); fg = im.crop((x0, y0, x1, y1)); al = A.crop((x0, y0, x1, y1))
    S = 448; f = r.uniform(.58, .9); k = S * f / max(fg.size); sz = (max(1, int(fg.width * k)), max(1, int(fg.height * k))); fg, al = fg.resize(sz, Image.LANCZOS), al.resize(sz, Image.LANCZOS); an = r.uniform(-9, 9); fg, al = fg.rotate(an, Image.BICUBIC, True), al.rotate(an, Image.BICUBIC, True)
    b = BG[r.integers(len(BG))]; z = r.uniform(.5, 1); c = int(min(b.size) * z); X, Y = r.integers(0, b.width - c + 1), r.integers(0, b.height - c + 1); b = b.crop((X, Y, X + c, Y + c)).resize((S, S), Image.LANCZOS).filter(ImageFilter.GaussianBlur(r.uniform(0, 3)))
    if r.random() < .5: b = b.transpose(Image.FLIP_LEFT_RIGHT)
    ox, oy = int((S - fg.width) * r.uniform(.2, .8)), int((S - fg.height) * r.uniform(.4, 1)); br = r.uniform(.65, 1.1); b = Image.new("RGB", (S, S), (236, 236, 238)) if mode == "cutcrop" else b; fg = ImageEnhance.Brightness(fg).enhance(br); b = b.copy(); b.paste(fg, (ox, oy), al)
    t = np.array([r.uniform(.9, 1.1), 1, r.uniform(.86, 1.1)]); b = Image.fromarray(np.clip(np.asarray(b, np.float32) * t, 0, 255).astype(np.uint8)); b = b.filter(ImageFilter.GaussianBlur(r.uniform(0, 1.0)))
    o = io.BytesIO(); b.save(o, "JPEG", quality=int(r.integers(45, 85))); o = Image.open(o).convert("RGB")
    if mode is None: return o
    c = max(fg.size) * 1.08; cx, cy = ox + fg.width / 2, oy + fg.height / 2; x0, y0 = min(max(0, cx - c / 2), S - min(c, S)), min(max(0, cy - c / 2), S - min(c, S)); return o.crop((int(x0), int(y0), int(min(S, x0 + c)), int(min(S, y0 + c))))
if __name__ == "__main__":
    import sys, random
    F = sorted(glob.glob("/a/img/*.jpg")); random.Random(3).shuffle(F); W = Image.new("RGB", (12 * 170, 4 * 172), "#888")
    for i, f in enumerate(F[:24]):
        im = Image.open(f).convert("RGB"); w = wild(im.copy(), f); im.thumbnail((166, 168)); w.thumbnail((168, 168)); W.paste(im, (i % 12 * 170, i // 12 * 344)); W.paste(w, (i % 12 * 170, i // 12 * 344 + 172))
    W.save("/c/wild.png")
