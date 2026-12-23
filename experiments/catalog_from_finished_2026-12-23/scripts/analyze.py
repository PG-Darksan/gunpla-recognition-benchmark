import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from crops import *
from math import sqrt,comb
from collections import Counter,defaultdict
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*sqrt(p*(1-p)/n+z*z/(4*n*n)); return round(100*(c-h)/d,1),round(100*(c+h)/d,1)
def mcnemar(b,c):
    n=b+c; return 1.0 if n==0 else min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n)
key=json.loads((WORK/'j1_key.json').read_text()); P={p['id']:p for p in PARTS}; VIS=json.loads((ROOM/'V/out/vis.json').read_text())
JO=ROOM/'judge/out'; R={}
J={}
for j in('opus','sonnet'):
    J[j]={r:{} for r in 'ABCDS'}
    for kid,slug,_,_ in KITS:
        f=JO/f'J1_{kid}_{j}.json'
        if not f.exists(): print('missing',f.name); continue
        d=json.loads(f.read_text())
        for v,r in key[kid].items():
            nos={e['no'] for e in load(r,kid)}; exp={p['id'] for p in parts_of(slug)}; assert set(d[v])==exp,(kid,v,set(d[v])^exp)
            for pid,x in d[v].items():
                if x['level']!='none': assert x['no'] in nos,(kid,v,pid,x)
                J[j][r][pid]=(x['level'],x.get('no') if x['level']!='none' else None)
def cov(m,ids=None):
    ids=[i for i in m if ids is None or i in ids]; c=Counter(m[i][0] for i in ids); n=len(ids); e,g=c['exact'],c['group']
    return {'n':n,'exact':e,'group':g,'none':c['none'],'exact_pct':round(100*e/n,1) if n else None,'any_pct':round(100*(e+g)/n,1) if n else None,'exact_ci':wilson(e,n),'any_ci':wilson(e+g,n)}
CAT=['armor_white','armor_color','frame_gray','weapon_equip']
R['coverage']={j:{r:{'all':cov(J[j][r]),**{c:cov(J[j][r],{i for i in P if P[i]['category']==c}) for c in CAT},**{'vis_'+v:cov(J[j][r],{i for i in VIS if VIS[i]['vis']==v}) for v in('full','partial','hidden')},**{k:cov(J[j][r],{p['id'] for p in parts_of(s)}) for k,s,_,_ in KITS}} for r in 'ABCDS'} for j in J}
ag={r:sum(J['opus'][r][i][0]==J['sonnet'][r][i][0] for i in J['opus'][r] if i in J['sonnet'][r]) for r in 'ABCDS'}
ag2={r:sum((J['opus'][r][i][0]!='none')==(J['sonnet'][r][i][0]!='none') for i in J['opus'][r] if i in J['sonnet'][r]) for r in 'ABCDS'}
agn={r:sum(J['opus'][r][i]==J['sonnet'][r][i] for i in J['opus'][r] if i in J['sonnet'][r]) for r in 'ABCDS'}
R['judge_agree']={'level':ag,'found':ag2,'level_and_no':agn}
def pair(a,b,f):
    ids=set(J['opus'][a])&set(J['opus'][b]); x=sum(f(J['opus'][b][i])and not f(J['opus'][a][i]) for i in ids); y=sum(f(J['opus'][a][i])and not f(J['opus'][b][i]) for i in ids); return {'gain':x,'loss':y,'p':round(mcnemar(x,y),4)}
ex=lambda t:t[0]=='exact'; an=lambda t:t[0]!='none'
R['pairs']={f'{a}->{b}':{'exact':pair(a,b,ex),'any':pair(a,b,an)} for a,b in('AB','BC','CD','AC','AD','SD')}
pr={}
for kid,*_ in KITS:
    f=JO/f'J2_{kid}.json'
    if not f.exists(): print('missing',f.name); continue
    d=json.loads(f.read_text()); es=load('D',kid); assert {str(e['no']) for e in es}==set(d),kid
    pr[kid]={'verdict':dict(Counter(v['verdict'] for v in d.values())),'crop':dict(Counter(v['crop'] for v in d.values() if v.get('crop'))),
      'vis_verdict':dict(Counter(d[str(e['no'])]['verdict'] for e in es if e['basis']=='visible')),'inf_verdict':dict(Counter(d[str(e['no'])]['verdict'] for e in es if e['basis']!='visible'))}
tot=lambda k:dict(sum((Counter(pr[x][k]) for x in pr),Counter()))
R['precision']={'kits':pr,'total':{k:tot(k) for k in('verdict','crop','vis_verdict','inf_verdict')}} if pr else {}
# colour agreement on matched parts (condition D, C, A)
CM={'white':'白','red':'赤','blue':'青','yellow':'黄','gray':'灰','black':'黒','pink':'ピンク赤桃橙朱','orange':'橙赤朱ピンク桃オレンジ'}
R['entries']={r:{k:{'n':len(load(r,k)),'visible':sum(e['basis']=='visible' for e in load(r,k)),'pieces':sum(int(e.get('qty') or 1) for e in load(r,k))} for k,*_ in KITS} for r in 'ABCDS'}
col={}
for r in 'ACD':
    ok=n=0; miss=[]
    for kid,slug,_,_ in KITS:
        es={e['no']:e for e in load(r,kid)}
        for p in parts_of(slug):
            lv,no=J['opus'][r].get(p['id'],('none',None))
            if lv=='exact':
                n+=1; c=es[no]['color']; g=CM[p['color_group']]; hit=any(ch in c for ch in g) or (p['color_group'] in('gray','black') and any(ch in c for ch in '灰黒')); ok+=hit
                if not hit: miss.append((p['id'],p['name_jp'],c))
    col[r]={'ok':ok,'n':n,'miss':miss}
R['color']=col
R['missed_D']=[(i,P[i]['name_jp'],P[i]['category'],VIS[i]['vis'],J['opus']['D'][i][0]) for i in sorted(J['opus']['D']) if J['opus']['D'][i][0]!='exact']
# usability tests
parts_off=json.loads((ADD/'secret_keys/parts_id_keys.json').read_text()); off={}
for b in range(1,5): off.update(json.loads(next((ADD/'results/c_opus/parts_id').glob(f'*_b{b}.json')).read_text())['answers'])
base={q:(k['kind']=='known' and off[q]['best']==k['gt_letter']) for q,k in parts_off.items()}
R['official']={'ok':sum(base.values()),'n':80,'unk_rej':sum(not off[q]['in_catalog'] for q,k in parts_off.items() if k['kind']=='unknown'),'false_rej':sum(not off[q]['in_catalog'] for q,k in parts_off.items() if k['kind']=='known')}
R['tests']={}
for t in('T_D_img','T_A_text','T_D_text'):
    kf=WORK/f'{t}_key.json'
    if not kf.exists() or not all((ROOM/t/'out'/f'b{i}.json').exists() for i in range(1,5)): continue
    K=json.loads(kf.read_text()); A={}
    for i in range(1,5): A.update(json.loads((ROOM/t/'out'/f'b{i}.json').read_text())['answers'])
    assert set(A)==set(K); kn=[q for q in K if K[q]['kind']=='known']; hit={q:K[q]['gt'] is not None and A[q]['best']==K[q]['gt'] for q in kn}
    # two candidates may map to the same generated entry -> identical cell; count separately
    r={'ok':sum(hit.values()),'n':80,'ci':wilson(sum(hit.values()),80),'with_entry':sum(K[q]['gt'] is not None for q in kn),'false_rej':sum(not A[q]['in_catalog'] for q in kn if K[q]['gt']),
       'unk_rej':sum(not A[q]['in_catalog'] for q in K if K[q]['kind']=='unknown'),'absent_rej':[sum(not A[q]['in_catalog'] for q in kn if K[q]['gt'] is None),sum(K[q]['gt'] is None for q in kn)]}
    for nm,f in(('category',lambda q:P[K[q]['true_id']]['category']),('vis',lambda q:VIS[K[q]['true_id']]['vis']),('level',lambda q:K[q]['level']),('tier',lambda q:P[K[q]['true_id']]['primary_tier'])):
        g=defaultdict(lambda:[0,0,0])
        for q in kn: g[f(q)][0]+=hit[q]; g[f(q)][1]+=1; g[f(q)][2]+=base[q]
        r[nm]={k:v for k,v in g.items()}
    x=sum(base[q] and not hit[q] for q in kn); y=sum(hit[q] and not base[q] for q in kn); r['vs_official']={'lost':x,'gained':y,'p':round(mcnemar(x,y),5)}
    c=[(A[q]['confidence'],hit[q]) for q in kn]; r['conf']={str(th):[sum(h for z,h in c if z>=th),sum(z>=th for z,_ in c)] for th in(.6,.7,.8,.9)}
    r['misses']=[(q,K[q]['true_id'],P[K[q]['true_id']]['name_jp'],K[q]['level'],K[q]['gt'],A[q]['best'],A[q]['confidence']) for q in kn if not hit[q]]
    r['hit']={K[q]['true_id']:hit[q] for q in kn}; R['tests'][t]=r
(WORK/'analysis.json').write_text(json.dumps(R,ensure_ascii=False,indent=1))
if __name__=='__main__':
    for j in R['coverage']:
        for r in 'ABCDS': print(j,r,{k:(v['exact'],v['group'],v['none']) for k,v in R['coverage'][j][r].items()})
    print(R['judge_agree']); print(R['pairs']); print(R['precision'].get('total')); print(R['entries']); print(R['color']); print(R['missed_D']); print(R['official']); print({t:{k:v for k,v in x.items() if k!='hit'} for t,x in R['tests'].items()})
