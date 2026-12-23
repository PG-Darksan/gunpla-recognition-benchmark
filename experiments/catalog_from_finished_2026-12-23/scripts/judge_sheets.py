"""Judge sheets: for one kit, the 20 ground-truth parts (runner + loose photo) on one image, with neutral ids G01.. and official names."""
import sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).parent))
from common import *
def build():
    out=ROOM/'judge/gt'; out.mkdir(parents=True,exist_ok=True)
    f=font(20); info={}
    for kid,slug,_,name in KITS:
        ps=parts_of(slug); C=5; cw,ch=400,250
        W=Image.new('RGB',(C*cw,4*ch),'white'); d=ImageDraw.Draw(W)
        for i,p in enumerate(ps):
            x,y=(i%C)*cw,(i//C)*ch
            d.rectangle((x+3,y+3,x+cw-4,y+ch-4),outline=(190,190,190),width=2)
            d.text((x+10,y+8),p['id'],font=f,fill='black')
            for j,s in enumerate(['runner','query']):
                im=fit(Image.open(ASSETS/f'parts/{s}/{p["id"]}.jpg'),185,205); W.paste(im,(x+10+j*193,y+36))
        W.save(out/f'{kid}.jpg',quality=92)
        info[kid]=[{'id':p['id'],'official_no':p['part_code'],'official_name':p['name_jp']} for p in ps]
    (out/'parts.json').write_text(json.dumps(info,ensure_ascii=False,indent=1))
if __name__=='__main__': build()
