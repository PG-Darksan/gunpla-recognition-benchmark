import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from deck_img import *
def query(q): return Image.open(ROOM/'T_D_img/sheets'/f'{q}.jpg').convert('RGB').crop((30,196,318,484))
def two(a,b,name,w=512,h=240,s=2):
    W=Image.new('RGB',(w*s,h*s),'#f6f4ee'); g=12*s; c=(w*s-g)//2; W.paste(cell(a,c,h*s),(0,0)); W.paste(cell(b,c,h*s),(c+g,0)); W.save(OUT/f'{name}.jpg',quality=88)
for pid,q in(('P51','P057'),('P01','P045')):
    k,e,l=match(pid); print(pid,e['name'],e['shape'],l); two(query(q),crop('D',k,e),f'fail_{pid}')
k,e,l=match('P33'); print(e); cell(query('P064'),500,480).save(OUT/'fail_P33.jpg',quality=88)
W=Image.new('RGB',(1560,520),'gray'); x=0
for n in('fail_P51','fail_P01','fail_P33'):
    im=Image.open(OUT/f'{n}.jpg'); im.thumbnail((510,500)); W.paste(im,(x,0)); x+=520
W.save(SP/'view/fail.jpg')
