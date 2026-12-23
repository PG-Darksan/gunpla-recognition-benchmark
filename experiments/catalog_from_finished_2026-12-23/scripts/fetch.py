import sys,time,urllib.request,concurrent.futures as cf
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from common import *
B='https://www.dalong.net/reviews/hg/'
SEL={'h191':['02','03','04','05','06','07','08','09','10','11','12','13','14','16','37','45'],
     'h234':['02','03','04','05','06','07','08','09','10','11','13','14','15','37','40'],
     'wmh03':['02','03','04','05','06','07','08','09','10','11','17','18','19','22','35'],
     'h171':['02','03','04','05','06','07','08','09','10','11','12','13','14','15','16','17','20','35']}
jobs=[]
for s,ns in SEL.items():
    for n in ns: jobs.append((f'{B}{s}/p/{s}_{n}.jpg',SP/f'raw/fin/{s}_{n}.jpg'))
MAN={'h191':'h191_m0005.JPG','h234':'h234m_0003.jpg','wmh03':'wmh03m_0003.jpg','h171':'h171_m0005.JPG'}
J={'h191':['head','body','arm','leg','gun','back'],'h234':['head','body','arm','leg','gun','back'],'wmh03':['head','body','arm','leg','gun','back'],'h171':['head','body','arm','leg','gun','back']}
def get(j):
    u,p=j
    if p.exists(): return u,'cached'
    for a in range(3):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0 (compatible; research-client/1.0)'}),timeout=25).read()
            p.write_bytes(b); im=Image.open(p); return u,im.size
        except urllib.error.HTTPError as e: return u,f'HTTP {e.code}'
        except Exception as e: err=repr(e); time.sleep(2)
    return u,err
if __name__=='__main__':
    if len(sys.argv)>1: jobs=[tuple([a.split('=')[0],SP/'raw/gt'/a.split('=')[1]]) for a in sys.argv[1:]]
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(get,jobs): print(*r)
