"""Blind judge inputs. J1: coverage (per kit, 5 catalogs under shuffled labels V1..V5). J2: precision + crop quality for run D."""
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from crops import *
import shutil
RUNS='ABCDS'
P1='''# 作業指示: 生成カタログの採点（網羅性）
あるプラモデルについて、公式の部品 20 個（正解）と、別々に作られた部品カタログ 5 種類（V1〜V5）があります。正解の各部品が、それぞれのカタログに載っているかを判定してください。どのカタログがどう作られたかは知らされていません。先入観なく同じ基準で採点してください。
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は読まないでください。

1. 正解の部品名を Read: {d}/parts.json
2. 正解の部品画像を Read: {d}/gt.jpg（各マスの左がランナー上、右が切り離した単体）
3. カタログ V1〜V5 を Read: {d}/V1.json 〜 {d}/V5.json。切り出し画像があるものは {imgs} も Read（# の番号が no に対応）
4. カタログごとに、20 部品それぞれについて最もよく対応する項目を 1 つ選び、`level` を付ける。
   - "exact": その項目は、この成形部品 1 種類だけを指している（名称の違い、左右の違いは問わない）
   - "group": その項目は、この部品を含むより大きなまとまりを指している（例: 正解は前半分だけなのに、項目は前後を合わせた胸全体）
   - "none": 対応する項目がない（場所・色・形のどれかが明らかに違うものは対応とみなさない）
   名前が似ているだけで選ばず、部品の画像の形・色と、項目の location・color・shape・切り出し画像が矛盾しないかを確かめる。
5. {o} へ Write: {{"V1": {{"P01": {{"no": 12, "level": "exact"}}, "P02": {{"no": null, "level": "none"}}, ...20 件}}, "V2": ..., "V5": ...}}（正しい JSON）
終わったら「done」とだけ返答してください。
'''
P2='''# 作業指示: 生成カタログの採点（正しさと画像の質）
あるプラモデルの部品カタログ（完成品写真から作られたもの）の全項目を、実物の部品写真と照合して採点してください。
使ってよいツールは Read と Write だけです。下に挙げたファイル以外は読まないでください。

1. カタログを Read: {d}/catalog.json
2. 切り出し画像を Read: {d}/crops.jpg（# の番号が no に対応。画像のない項目もある）
3. 実物の全部品をバラして並べた写真を Read: {js}
4. 項目ごとに 2 つを判定する。
   `verdict`:
   - "single": 実物に対応する成形部品が 1 種類あり、項目はそれだけを指している
   - "merged": 実物では 2 種類以上に分かれている部品を 1 項目にまとめている
   - "wrong": 対応する部品が実物に存在しない（分割の仕方や形・色が明らかに違う）
   - "duplicate": 他の項目と同じ実物部品を指している（後の番号のほうを duplicate とする）
   - "unsure": 写真からは判断できない
   `crop`（画像がある項目だけ。ない場合は null）:
   - "good": その部品が画像の主役で、形の大半が写っている
   - "partial": 写ってはいるが、大きく欠ける・他の部品のほうが目立つ
   - "wrong": その部品が写っていない
5. {o} へ Write: {{"1": {{"verdict": "single", "crop": "good"}}, "2": ...}}（全項目、キーは no の文字列、正しい JSON）
終わったら「done」とだけ返答してください。
'''
def build1(only):
    rng=random.Random(20261223); key={}
    info=json.loads((ROOM/'judge/gt/parts.json').read_text())
    for kid,slug,_,_ in KITS:
        d=ROOM/'judge/J1'/kid; d.mkdir(parents=True,exist_ok=True); (ROOM/'judge/out').mkdir(exist_ok=True)
        shutil.copy(ROOM/'judge/gt'/f'{kid}.jpg',d/'gt.jpg'); (d/'parts.json').write_text(json.dumps(info[kid],ensure_ascii=False,indent=1))
        order=list(RUNS); rng.shuffle(order)
        if kid not in only: key[kid]={f'V{i+1}':r for i,r in enumerate(order)}; continue
        key[kid]={f'V{i+1}':r for i,r in enumerate(order)}; imgs=[]
        for v,r in key[kid].items():
            es=[{k:e.get(k) for k in('no','name','location','color','qty','shape')} for e in load(r,kid)]
            (d/f'{v}.json').write_text('[\n'+',\n'.join(json.dumps(e,ensure_ascii=False) for e in es)+'\n]')
            if contact(r,kid,d/f'{v}.jpg'): imgs.append(str(d/f'{v}.jpg'))
        for j in ('opus','sonnet'):
            (d/f'prompt_{j}.md').write_text(P1.format(d=d,imgs='、'.join(imgs),o=ROOM/'judge/out'/f'J1_{kid}_{j}.json'))
    (WORK/'j1_key.json').write_text(json.dumps(key,indent=1))
def build2(only,run='D'):
    for kid,slug,_,_ in KITS:
        if kid not in only: continue
        d=ROOM/'judge/J2'/kid; d.mkdir(parents=True,exist_ok=True); js=[]
        for p in sorted((SP/'raw/gt').glob(f'{slug}_j_*.jpg')):
            im=Image.open(p).convert('RGB'); s=min(2,1500/max(im.size)); im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS).save(d/p.name.replace(slug+'_',''),quality=92); js.append(str(d/p.name.replace(slug+'_','')))
        es=[{k:e.get(k) for k in('no','name','location','color','qty','shape','basis')} for e in load(run,kid)]
        (d/'catalog.json').write_text('[\n'+',\n'.join(json.dumps(e,ensure_ascii=False) for e in es)+'\n]'); contact(run,kid,d/'crops.jpg')
        (d/'prompt.md').write_text(P2.format(d=d,js='、'.join(js),o=ROOM/'judge/out'/f'J2_{kid}.json'))
if __name__=='__main__': only=[k for k,*_ in KITS if all((ROOM/r/'out'/f'{k}.json').exists() for r in RUNS)] if len(sys.argv)<2 else sys.argv[1:]; build1(only); build2(only); print('built',only)
