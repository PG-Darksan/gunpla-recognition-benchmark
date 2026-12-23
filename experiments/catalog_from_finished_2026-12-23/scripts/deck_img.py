import sys,json; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from crops import *
from pathlib import Path
OUT=SP/'deck/img'; A=Path(ASSETS)/'parts'; key=json.loads((WORK/'j1_key.json').read_text()); PM={p['id']:p for p in PARTS}
kid_of={p['id']:k for k,s,_,_ in KITS for p in parts_of(s)}
def match(pid,run='D'):
    k=kid_of[pid]; v=[a for a,b in key[k].items() if b==run][0]; y=json.loads((ROOM/'judge/out'/f'J1_{k}_opus.json').read_text())[v][pid]
    es={e['no']:e for e in load(run,k)}; return k,es.get(y.get('no')),y['level']
def cell(im,w,h,bg='#ffffff'):
    W=Image.new('RGB',(w,h),bg)
    if im is None: return W
    r=min((w-12)/im.width,(h-12)/im.height); im=im.resize((max(1,int(im.width*r)),max(1,int(im.height*r))),Image.LANCZOS); W.paste(im,((w-im.width)//2,(h-im.height)//2)); return W
def runner(pid):
    im=Image.open(A/'runner'/f'{pid}.jpg').convert('RGB'); return im
def trim(im):   # drop flat letterbox around runner crops
    import numpy as np
    a=np.asarray(im).astype(int); bg=a[2,2]; m=(abs(a-bg).sum(2)>14); ys=np.where(m.mean(1)>.05)[0]; xs=np.where(m.mean(0)>.05)[0]
    return im.crop((xs[0],ys[0],xs[-1]+1,ys[-1]+1)) if len(xs) and len(ys) else im
def pair(pid,name,w=392,h=200,s=2):
    k,e,l=match(pid); W=Image.new('RGB',(w*s,h*s),'#f6f4ee'); g=8*s; c=(w*s-g)//2
    W.paste(cell(trim(runner(pid)),c,h*s),(0,0)); W.paste(cell(crop('D',k,e) if e else None,c,h*s),(c+g,0)); W.save(OUT/f'{name}.jpg',quality=88); return k,e['name'] if e else None,l
if __name__=='__main__':
    for pid in ['P16','P14','P40','P36','P29','P57','P60','P72']: print(pid,PM[pid]['name_jp'],pair(pid,f'pair_{pid}'))
    for pid in ['P11','P15','P47']: print(pid,PM[pid]['name_jp'],pair(pid,f'bad_{pid}',w=480,h=240))
    # input photos for one kit
    ps=sorted((ROOM/'D/K1').glob('photo_*.jpg')); print(len(ps),[Image.open(p).size for p in ps][:4])
    cw,ch=460,460; W=Image.new('RGB',(7*cw+6*16,2*ch+16),'#f6f4ee')
    for i,p in enumerate(ps[:14]): W.paste(cell(Image.open(p).convert('RGB'),cw,ch),((i%7)*(cw+16),(i//7)*(ch+16)))
    W.save(OUT/'inputs.jpg',quality=85); print(W.size)
    # catalogue cards: real entries from the generated catalogue
    for k,no in [('K1',75),('K1',56),('K1',12),('K1',54),('K1',24),('K1',61)]:
        e={x['no']:x for x in load('D',k)}[no]; cell(crop('D',k,e),480,400).save(OUT/f'card_{k}_{no}.jpg',quality=88); print(e)
