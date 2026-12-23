import json,collections,sys
from pathlib import Path
from datetime import datetime
SP=Path(__file__).resolve().parents[1]; T=Path(__import__('os').environ['TASKS_DIR'])  # サブエージェントの作業記録（保存対象外）
ts=lambda s: datetime.fromisoformat(s.replace('Z','+00:00')); R=str(SP/'room')+'/'
def allowed(label,p):
    if not p.startswith(R): return False
    q=p[len(R):]; run=label.split('_')[0]
    if run in 'ABCDS': return q=='spec_gen.md' or (q.startswith(run+'/') and '/out/' not in '/'+q)
    if run=='V': return q.startswith('V/prompt') or q.startswith('judge/gt/') or q.startswith('C/K') and q.endswith('.jpg')
    kid=label.split('_')[1]
    if run in('J1o','J1s'): return q.startswith(f'judge/J1/{kid}/')
    if run=='J2': return q.startswith(f'judge/J2/{kid}/')
    if run[0]=='T': return q.startswith(label.rsplit('_b',1)[0]+'/') and '/out/' not in q
out={}
for label,a in json.loads((SP/'work/agents.json').read_text()).items():
    f=T/f'{a}.output'
    if not f.exists(): print(label,'missing'); continue
    rows=[json.loads(l) for l in open(f) if l.strip()]; m=collections.Counter(); u=collections.Counter(); seen=set(); bad=[]; other=[]; nr=0
    for r in rows:
        if r.get('type')!='assistant': continue
        g=r['message']; m[g.get('model')]+=1
        for c in g.get('content',[]):
            if c.get('type')=='tool_use':
                p=(c.get('input') or {}).get('file_path','')
                if c['name']=='Read':
                    nr+=1
                    if not allowed(label,p): bad.append(p)
                elif c['name']=='Write':
                    if '/out/' not in p: bad.append('W:'+p)
                elif c['name']!='SubagentHandback': other.append((c['name'],json.dumps(c.get('input'))[:200]))
        if g.get('id') in seen: continue
        seen.add(g.get('id')); us=g.get('usage',{}); u['calls']+=1
        for k,v in(('in','input_tokens'),('cw','cache_creation_input_tokens'),('cr','cache_read_input_tokens'),('out','output_tokens')): u[k]+=us.get(v,0) or 0
    t=[ts(r['timestamp']) for r in rows if r.get('timestamp')]
    out[label]={'models':dict(m),'reads':nr,'bad':bad,'other':other,'usage':dict(u),'sec':(max(t)-min(t)).total_seconds() if t else None,'done':any('SubagentHandback' in json.dumps(r) for r in rows[-6:])}
    print(f"{label:8s} {list(m)} reads={nr} bad={bad} other={other} {dict(u)} {out[label]['sec']:.0f}s done={out[label]['done']}")
(SP/'work/audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
