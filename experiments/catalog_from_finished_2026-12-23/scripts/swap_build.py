"""Usability test: the SAME 100 questions as last time (same query, same candidate set & order), but every candidate
is shown through the generated catalog (crop + generated name/colour/shape) instead of the official runner photo.
A candidate that the judge could not find in the generated catalog is removed. usage: swap_build.py <run> [img|text]"""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from crops import *
KEYS=json.loads((ADD/'secret_keys/parts_id_keys.json').read_text())
PBY={p['id']:p for p in PARTS}; K_OF={s:k for k,s,_,_ in KITS}
def mapping(run,judge='opus'):
    key=json.loads((WORK/'j1_key.json').read_text()); m={}
    for kid,*_ in KITS:
        j=json.loads((ROOM/'judge/out'/f'J1_{kid}_{judge}.json').read_text()); v=[a for a,r in key[kid].items() if r==run][0]
        for pid,x in j[v].items():
            m[pid]=(kid,x['no'],x['level']) if x.get('no') is not None and x['level']!='none' else (kid,None,'none')
    return m
P='''# 作業指示: 部品の特定（ブラインド）
切り離した単体の部品（クエリ）が、部品カタログのどの項目かを当ててください。カタログは「完成品の写真」から作られたものです。{kind}
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は一切読まないでください。

1. 問題文を Read: {b}（全 25 問。`candidates` は候補の記号と、カタログに書かれた製品名・部品名・場所・色・形の説明）
2. `sheet` の画像を 25 枚すべて Read（並列で）。左がクエリ{right}。クエリは 0〜360° 任意に回転していることがある。
3. 判定ルール
   - `best`: 最も近い候補の記号 1 文字。候補にないと思う場合も最も近い 1 文字を必ず書く（候補が 0 個の問題だけは null）。
   - `in_catalog`: クエリが候補のどれかと同じ部品なら true、どれとも違うなら false。
   - `confidence`: 0.00〜1.00（確実に一致=0.95 前後、迷い=0.60〜0.80、カタログ外=0.05〜0.35）。
4. {o} へ Write: {{"answers": {{"P001": {{"best": "C", "in_catalog": true, "confidence": 0.94}}, ... 25 問}}}}（正しい JSON）
終わったら「done」とだけ返答してください。
'''
def build(run,mode='img'):
    m=mapping(run); name=f'T_{run}_{mode}'; d=ROOM/name; (d/'sheets').mkdir(parents=True,exist_ok=True); (d/'out').mkdir(exist_ok=True)
    cat={kid:{e['no']:e for e in load(run,kid)} for kid,*_ in KITS}; kn={k:n for k,_,_,n in KITS}
    W,H,L=1280,660,350; bat=[[] for _ in range(4)]; tkey={}; f=font(20); f2=font(15)
    for qid,q in KEYS.items():
        qp=ASSETS/'parts'/('query' if q['kind']=='known' else 'unknown')/f"{q['true_id']}.jpg"
        c=Image.new('RGB',(W if mode=='img' else L,H),(248,248,246)); dr=ImageDraw.Draw(c)
        qi=fit(Image.open(qp),310,310); c.paste(qi,((L-qi.width)//2,(H-qi.height)//2+12)); dr.text((14,14),f'{qid} QUERY PART',font=f,fill=(20,23,26))
        if mode=='img': dr.line((L,0,L,H),fill=(185,185,185),width=3)
        cands={}; has=None
        for (r,k),(let,pid) in zip([(0,0),(0,1),(0,2),(1,0),(1,1)],q['letter_map'].items()):
            kid,no,lev=m[pid]
            if no is None: continue
            e=cat[kid][no]; cands[let]=f"{kn[kid]} / {e['name']}（{e['location']}・{e['color']}・{e.get('shape') or ''}）"
            if pid==q['true_id']: has=let
            if mode=='img':
                x0,y0=L+12+k*304,12+r*318; dr.rectangle((x0,y0,x0+294,y0+308),fill='white',outline=(200,200,200),width=2); dr.text((x0+10,y0+8),f'CAND {let}',font=f,fill=(29,78,216))
                cr=crop(run,kid,e) if run!='A' else None
                if cr is None: dr.text((x0+60,y0+150),'（画像なし・説明文のみ）',font=f2,fill=(120,120,120))
                else: cr=fit(cr,260,260); c.paste(cr,(x0+(294-cr.width)//2,y0+42+(260-cr.height)//2))
        sp=d/'sheets'/f'{qid}.jpg'; c.save(sp,quality=90)
        bat[q['batch']-1].append({'qid':qid,'sheet':str(sp),'candidates':cands}); tkey[qid]={'kind':q['kind'],'true_id':q['true_id'],'gt':has,'official_gt':q['gt_letter'],'level':m[q['true_id']][2] if q['kind']=='known' else None}
    for i,b in enumerate(bat,1):
        (d/f'batch_{i}.json').write_text(json.dumps(b,ensure_ascii=False,indent=1))
        (d/f'prompt_{i}.md').write_text(P.format(kind='' if mode=='img' else '候補の画像はなく、文章だけで照合します。',right='、右が候補（完成品写真からの切り出し）' if mode=='img' else 'の画像だけ',b=d/f'batch_{i}.json',o=d/'out'/f'b{i}.json'))
    (WORK/f'{name}_key.json').write_text(json.dumps(tkey,indent=1)); print(name,'known with entry',sum(v['gt'] is not None for v in tkey.values() if v['kind']=='known'),'/ official',sum(v['official_gt'] is not None for v in tkey.values() if v['kind']=='known'))
if __name__=='__main__': build(sys.argv[1],sys.argv[2])
