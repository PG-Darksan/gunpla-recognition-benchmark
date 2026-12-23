import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
SEL={'h191':['02','03','04','05','06','07','08','09','10','11','12','16','14','45'],
     'h234':['02','03','04','05','06','07','08','09','10','11','13','14','15','40'],
     'wmh03':['02','03','04','05','06','07','08','09','10','11','17','18','19','35'],
     'h171':['02','03','04','05','06','07','09','10','11','12','13','15','16','20']}
key={}
for run,n in [('B',3),('C',14),('D',14),('S',14)]:
    for kid,slug,_,name in KITS:
        d=ROOM/run/kid; d.mkdir(parents=True,exist_ok=True); (ROOM/run/'out').mkdir(exist_ok=True)
        for i,no in enumerate(SEL[slug][:n],1):
            im=Image.open(SP/f'raw/fin/{slug}_{no}.jpg').convert('RGB'); s=min(2.0,1400/max(im.size))
            im=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS); im.save(d/f'photo_{i:02d}.jpg',quality=93)
            key[f'{kid}/photo_{i:02d}']=f'{slug}_{no}'
(WORK/'photo_key.json').write_text(json.dumps(key,indent=1))
