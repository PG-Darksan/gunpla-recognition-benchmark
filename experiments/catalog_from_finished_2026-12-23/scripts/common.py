import json, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
SP=Path(__file__).resolve().parents[1]; WORK=SP/'work'; ROOM=SP/'room'
REPO=Path(__file__).resolve().parents[3]; ASSETS=REPO/'docs/assets'
ADD=REPO/'experiments/multimodel_vlm_addendum_2026-12-23'
BENCH=json.loads((REPO/'docs/data/benchmark_data.json').read_text())
PARTS=BENCH['parts_benchmark']['parts']
KITS=[('K1','h191','K001','HGUC RX-78-2 ガンダム (REVIVE)'),('K2','h234','K007','HGUC シャア専用ザクII (REVIVE)'),
      ('K3','wmh03','K032','HG ガンダムエアリアル'),('K4','h171','K023','HGCE エールストライクガンダム')]
def parts_of(slug): return [p for p in PARTS if p['slug']==slug]
def font(sz):
    for f in ['/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf']:
        if Path(f).exists(): return ImageFont.truetype(f,sz)
    return ImageFont.load_default(size=sz)
def fit(im,w,h):
    im=im.convert('RGB'); r=min(w/im.width,h/im.height); return im.resize((max(1,round(im.width*r)),max(1,round(im.height*r))),Image.LANCZOS)
