"""Validate generated catalogs, cut crops from the finished-product photos, build numbered contact sheets."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
def load(run,kid):
    d=json.loads((ROOM/run/'out'/f'{kid}.json').read_text()); return d['entries']
def crop(run,kid,e,pad=0.06):
    if not e.get('photo') or not e.get('bbox'): return None
    im=Image.open(ROOM/run/kid/Path(e['photo']).name).convert('RGB'); w,h=im.size
    x0,y0,x1,y1=[float(v)/1000 for v in e['bbox']]; x0,x1=sorted((x0,x1)); y0,y1=sorted((y0,y1))
    px,py=(x1-x0)*pad+0.004,(y1-y0)*pad+0.004
    b=(max(0,int((x0-px)*w)),max(0,int((y0-py)*h)),min(w,int((x1+px)*w)),min(h,int((y1+py)*h)))
    return im.crop(b) if b[2]-b[0]>5 and b[3]-b[1]>5 else None
def contact(run,kid,dst,C=8,cw=190,ch=214):
    es=load(run,kid); vis=[(e,crop(run,kid,e)) for e in es]; vis=[(e,c) for e,c in vis if c is not None]
    if not vis: return 0
    R=-(-len(vis)//C); W=Image.new('RGB',(C*cw,R*ch),'white'); d=ImageDraw.Draw(W); f=font(20)
    for i,(e,c) in enumerate(vis):
        x,y=(i%C)*cw,(i//C)*ch; d.rectangle((x+2,y+2,x+cw-3,y+ch-3),outline=(200,200,200))
        d.text((x+8,y+5),f"#{e['no']}",font=f,fill='black'); c=fit(c,cw-12,ch-36); W.paste(c,(x+(cw-c.width)//2,y+30+(ch-36-c.height)//2))
    W.save(dst,quality=92); return len(vis)
if __name__=='__main__':
    for run in 'ABCDS':
        for kid,*_ in KITS:
            p=ROOM/run/'out'/f'{kid}.json'
            if not p.exists(): print(run,kid,'pending'); continue
            es=load(run,kid); nos=[e['no'] for e in es]; assert len(set(nos))==len(nos),(run,kid,'dup no')
            v=sum(e['basis']=='visible' for e in es); c=sum(crop(run,kid,e) is not None for e in es) if run!='A' else 0
            print(run,kid,'entries',len(es),'visible',v,'crops',c,'pieces',sum(int(e.get('qty') or 1) for e in es))
