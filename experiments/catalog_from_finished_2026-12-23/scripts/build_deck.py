import json
from pathlib import Path
SP=Path(__file__).resolve().parents[1]; D=SP/'deck/project'; (D/'slides').mkdir(parents=True,exist_ok=True)
SRC=SP.parent/'multimodel_vlm_addendum_2026-12-23/deck/project/deck.css'
R=json.loads((SP/'work/analysis.json').read_text()); CV=R['coverage']['opus']; T=R['tests']['T_D_img']; TA=R['tests']['T_A_text']; PT=R['precision']['total']; PK=R['precision']['kits']
B={'inputs':'ac00f588bedbaa38d46bf7052c65ab9b','c75':'12c2a7004b36b985a88466460da34f66','c56':'d385bd002d445729b4b8eee914969979','c12':'35ae72c88b4cd944fee2a4f3229fdaf7','c54':'7424d410d207e461ffa5c0968385aafd','c24':'3e4d299f6373b2ebb33f2a43f95e2ee8','c61':'4f3486b2c07483f42973d3ac01b1380f',
'P16':'8a6d1c06ae195bf88f7ef5f6db7cf411','P14':'6b5221406a83451a0bea94aa6a0e4834','P40':'41dddad92a9db6e66c8aa510f962ae5c','P36':'12fddb124243802250236b590a5d2175','P29':'bb9c1ad89fd4893a552d216c5077ce90','P57':'6846196476c1da34ddfed0eff1816e9a','P60':'709e6b08b4d84a16f4e2183b91f6e9fb','P72':'4680997e01b51a89c882e45e40035203',
'f51':'77203b6b39227f12eb93fd3825f6971b','f01':'9d6e4749befacfa8c31edda433535309','f33':'e7687d3d8d82259a2eb007a9862f29eb'}
S={}
def slide(i,eb,title,body,foot=None,notes=None):
    S[i]=f'<section id="{i}" lang="ja" class="s">\n  <p class="eyebrow">{eb}</p>\n  <h2 class="title">{title}</h2>\n{body}\n'+(f'  <p class="foot">{foot}</p>\n' if foot else '')+(f'  <aside>{notes}</aside>\n' if notes else '')+'</section>\n'
E1,E2,E3,E4,E5,E6='01　結論','02　検証の進め方','03　作れたか','04　使えるか','05　提案','付録'
S['cover']='''<section id="cover" lang="ja" class="s-dark">
  <p class="cv-eyebrow">検証レポート　2026 年 12 月 23 日</p>
  <div class="spacer"></div>
  <div class="cv-rule"></div>
  <h1 class="cv-title">完成品の写真から<br>部品カタログを作る</h1>
  <p class="cv-sub">公式の部品カタログなしで、どこまで作れて、どこまで使えるか</p>
  <p class="cv-meta">ガンプラ 4 キット × 5 条件　／　正解部品 80 個で採点　／　前回と同じ 100 問で実用テスト</p>
</section>
'''
d=CV['D']['all']; assert (d['exact'],d['group'],d['none'],T['ok'],R['official']['ok'],T['category']['frame_gray'],T['category']['weapon_equip'][0])==(73,5,2,61,70,[9,20,15],20)
slide('summary',E1,'結論: 外装と武器は作れる。内部フレームは足りない','''  <div class="grid3">
    <div class="kpi"><p class="strong">カタログに載った割合</p><p class="hero-a">91%</p><p class="small-d">正解部品 80 個のうち 73 個が、独立した 1 項目として載った。まとめて載った 5 個も含めると 97.5%。</p></div>
    <div class="kpi"><p class="strong">実用テストの正解率</p><p class="hero">76%</p><p class="small-d">作ったカタログだけで単体の部品を当てた割合。80 問中 61 問。公式カタログでは 70 問（87.5%）。</p></div>
    <div class="kpi"><p class="strong">うち内部フレームの正解数</p><p class="hero">9/20</p><p class="small-d">公式カタログでは 15 / 20。公式との差 9 問のうち 6 問が内部フレームに集まった。</p></div>
  </div>
  <div class="spacer"></div>
  <p class="lead">武器・装備は 20 問すべて正解し、公式カタログと同じ成績だった。写真に写らない骨組みだけを別の資料で補えば、実用に近づく。</p>''','写真 14 枚と製品名を渡した条件。採点も AI が行った')
slide('question',E1,'今回の問い: カタログがない製品でも、自分で作れるか','''  <p class="strong">前回: 公式カタログを渡した</p>
  <div class="gap-s"></div>
  <div class="flow">
    <div class="step"><p class="step-no">材料</p><p class="strong">公式の部品写真</p><p class="small">ランナー（枠）に付いた部品を 1 個ずつ撮ったもの</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step"><p class="step-no">カタログ</p><p class="strong">人が用意した部品一覧</p><p class="small">4 キット × 20 部品</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step"><p class="step-no">部品の特定</p><p class="strong">正解率 87.5%</p><p class="small">単体の部品写真が、どの部品かを当てる</p></div>
  </div>
  <div class="gap"></div>
  <p class="strong">今回: カタログ作りから AI に任せた</p>
  <div class="gap-s"></div>
  <div class="flow">
    <div class="step"><p class="step-no">材料</p><p class="strong">完成品の写真 14 枚</p><p class="small">組み立て済みの全身、寄り、武器の写真だけ</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step-k"><p class="step-no-k">カタログ（今回の検証対象）</p><p class="strong-k">AI が部品に分けて作る</p><p class="small-k">名前・色・個数・形・切り出し画像</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step"><p class="step-no">部品の特定</p><p class="strong">正解率 76.3%</p><p class="small">問題と候補の並びは前回と同じにした</p></div>
  </div>''','部品の特定は、どちらも Claude Opus 5.6 が判定した')
slide('method',E2,'条件: 写真の枚数と製品名を変えて 5 通りで作らせた','''  <table class="tbl-l">
    <tr><th style="width:120px">条件</th><th style="width:560px">AI に渡したもの</th><th style="width:984px">確かめたいこと</th></tr>
    <tr><td>A</td><td>製品名だけ（写真なし）</td><td>AI の知識だけで、どこまで書けてしまうか</td></tr>
    <tr><td>B</td><td>写真 3 枚（製品名なし）</td><td>少ない写真でも足りるか</td></tr>
    <tr><td>C</td><td>写真 14 枚（製品名なし）</td><td>写真だけで作れるか</td></tr>
    <tr class="r-hl"><td>D</td><td>写真 14 枚 ＋ 製品名</td><td>実際の使い方に最も近い本命の条件</td></tr>
    <tr><td>S</td><td>D と同じ材料、軽量モデル</td><td>安い Sonnet 5.6 でも足りるか（A〜D は Opus 5.6）</td></tr>
  </table>
  <div class="gap"></div>
  <div class="grid3">
    <div class="q"><p class="strong">採点 1: 載っているか</p><p class="small">正解部品 80 個がカタログにあるか。条件名を伏せ、2 種類の AI が別々に採点した。</p></div>
    <div class="q"><p class="strong">採点 2: 正しいか</p><p class="small">条件 D の全 377 項目を、分解した実物の部品写真と照合した。</p></div>
    <div class="q"><p class="strong">採点 3: 使えるか</p><p class="small">前回と同じ 100 問を、カタログだけ差し替えて解かせた。</p></div>
  </div>''','対象は HGUC ガンダム、HGUC シャア専用ザクII、HG ガンダムエアリアル、HGCE エールストライクガンダム')
slide('inputs',E2,'材料: 組み立て済みの写真 14 枚から作らせた',f'''  <img class="im" src="/_blob/{B['inputs']}" alt="HGUC ガンダムの完成品写真 14 枚。全身の前後と斜め、上半身と脚の寄り、武器一式、盾の裏側、可動ポーズ" style="width:1664px; height:410px">
  <div class="gap"></div>
  <div class="grid3">
    <div class="q"><p class="strong">写っているもの</p><p class="small">全身の前後と斜め、上半身と脚の寄り、武器一式、盾の裏側、足裏が見える可動ポーズ。</p></div>
    <div class="q"><p class="strong">渡さなかったもの</p><p class="small">説明書、部品表、ランナーの写真、分解した部品の写真。Web 検索も禁止した。</p></div>
    <div class="q"><p class="strong">守られたかの確認</p><p class="small">全 34 作業の記録を調べた。読んだファイル 617 件に、指定外のものはなかった。</p></div>
  </div>''','例は HGUC ガンダム。写真の出典: dalong.net。ほかの 3 キットも、ほぼ同じ構成で 14 枚ずつ選んだ')
cards=[('c75','シールド表面','赤・1 個','縦長六角形の大きな板。四角い窓穴と丸穴付き突起2つ'),('c56','バックパック本体','灰・1 個','逆台形の箱。上部に丸い溝付き円2つと中央の丸穴'),('c12','襟','黄・1 個','首を囲む台形の枠。前側にV字の縁と横スリット数段'),
('c54','足裏 つま先側','赤・2 個','先が台形に尖る靴底の前側。裏面に溝と凹みの模様'),('c24','リアスカート','白・2 個','四角い板状の装甲。黄色い箱用の四角い穴と角の溝'),('c61','ビームライフル 左側','灰・1 個','銃を縦に割った左半分。銃身・四角い本体・銃把が一体')]
slide('catalog',E3,'できたもの: 名前・色・個数・形・画像が付いた部品一覧','  <div class="cards">\n'+'\n'.join(f'''    <div class="card"><img src="/_blob/{B[k]}" alt="生成カタログの画像: {n}" style="width:180px; height:160px"><div class="card-t"><p class="strong">{n}</p><p class="small-d">{c}</p><p class="small">{s}</p></div></div>''' for k,n,c,s in cards)+'''
  </div>
  <div class="spacer"></div>
  <p class="lead">4 キットで 377 項目。うち 346 項目には、完成品の写真から切り出した画像が付いた。</p>''','HGUC ガンダム（条件 D）の 86 項目から 6 項目を、AI が書いた文のまま掲載（1 枚目の名前は「（赤い板）」を省略）')
prs=[('P16','シールド前面','ガンダム'),('P14','バックパック本体','ガンダム'),('P40','ヒート・ホーク','シャア専用ザクII'),('P36','ドラムマガジン','シャア専用ザクII'),('P29','ふくらはぎ外側','シャア専用ザクII'),('P57','シールド中央パーツ','エアリアル'),('P60','ビームエフェクト','エアリアル'),('P72','胴体のフレーム','エールストライク')]
slide('pairs',E3,'実物との比較: 外から見える部品は、形までよく合う','  <div class="grid4">\n'+'\n'.join(f'''    <div class="pr"><img src="/_blob/{B[k]}" alt="{n}の比較。左が実物の部品、右が生成カタログの画像" style="width:392px; height:200px"><p class="strong">{n}</p><p class="small">{kit}</p></div>''' for k,n,kit in prs)+'\n  </div>','各組の左が実物の部品（ランナー上）、右が AI が完成品の写真から切り出したカタログ画像')
def cr(lbl,k,b=False):
    c=CV[k]['all']; w=7.5
    return f'''      <div class="row-l"><p class="lab-{'lb' if b else 'l'}" style="width:340px">{lbl}</p><div class="stack"><div class="{'bl-t' if b else 'bl-f'}" style="width:{c['exact']*w}px"></div><div class="bl" style="width:{c['group']*w}px"></div></div><p class="val{'-b' if b else ''}">{int(c['exact']/80*1000+.5)/10:.1f}%</p></div>'''
slide('coverage',E3,'網羅性: 写真 14 枚で、正解部品の 9 割以上が載った','''  <div class="legend">
    <div class="lg"><div class="sw sw-f"></div><p class="small-d">独立した 1 項目として載った（濃色・赤、右の数値）</p></div>
    <div class="lg"><div class="sw sw-g"></div><p class="small-d">ほかの部品とまとめて載った</p></div>
  </div>
  <div class="cols">
    <div class="chart-l" style="flex:1">
'''+'\n'.join([cr('A　製品名だけ','A'),cr('B　写真 3 枚','B'),cr('C　写真 14 枚','C'),cr('D　写真 14 枚＋製品名','D',True),cr('S　D と同じ・軽量モデル','S')])+'''
      <div class="gap-s"></div>
      <p class="strong">効いたのは写真の枚数で、製品名ではない</p>
      <p class="small">3 枚から 14 枚に増やすと 10 個増え、減った部品はなかった（p = 0.002）。製品名を足しても増えず、C と D の差 3 個は誤差の範囲だった（p = 0.25）。</p>
    </div>
    <div class="side">
      <div class="kpi"><p class="mid">67.5%</p><p class="small">写真なしでも載った割合。有名なキットなので、AI は一般的な部品構成を知っている。</p></div>
      <div class="kpi"><p class="mid">78 / 80</p><p class="small">2 種類の AI の採点で「載っている・いない」が一致した数（条件 D）。</p></div>
    </div>
  </div>''','正解部品 80 個に対する割合。p は同じ部品どうしの比較（マクネマー検定）')
def rr(l,k,b=False):
    c=CV['D'][k]; w=340/c['n']
    return f'''      <div class="row-l"><p class="lab-l" style="width:220px">{l}</p><div class="stack"><div class="{'bl-t' if b else 'bl-f'}" style="width:{c['exact']*w:.0f}px"></div><div class="bl" style="width:{c['group']*w:.0f}px"></div></div><p class="val-b">{c['exact']} / {c['n']}</p></div>'''
slide('where',E3,'漏れた場所: 一部しか写らない部品と、内部フレーム','''  <div class="cols">
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">写真への写り方</p>
      <div class="chart-l">
'''+'\n'.join([rr('はっきり写る','vis_full'),rr('一部だけ見える','vis_partial',True),rr('まったく写らない','vis_hidden')])+'''
      </div>
      <p class="small">はっきり写る 56 個は、54 個が独立した項目になり、残る 2 個もまとめて載った。</p>
    </div>
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">部品の種類</p>
      <div class="chart-l">
'''+'\n'.join([rr('外装（主要色）','armor_white'),rr('武器・装備','weapon_equip'),rr('外装（差し色）','armor_color'),rr('内部フレーム','frame_gray',True)])+'''
      </div>
      <p class="small">どこにも載らなかった 2 個は、ガンダムの膝関節ディスクと、ストライクの太もも内部プレート。</p>
    </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">まったく写らない 1 個は、AI が構造から推測して書いた。ただし画像は付かない。</p>''','条件 D。濃い棒と赤い棒は独立した項目、灰色の棒はまとめて載ったもの。写り方の分類は別の AI が判定した')
v=PT['verdict']; assert sum(v.values())==377 and PT['crop']=={'good':287,'partial':58,'wrong':1}
W=1664/377
slide('quality',E3,'正しさ: 7 割は実物の 1 部品と一致、2 割弱は分けすぎ',f'''  <p class="strong">全 377 項目の内訳</p>
  <div class="gap-s"></div>
  <div class="stack">
    <div class="seg seg-f" style="width:{v['single']*W:.0f}px; height:72px"><p class="seg-n">一致 {v['single']}</p></div>
    <div class="seg seg-g" style="width:{v['duplicate']*W:.0f}px; height:72px"><p class="seg-d">重複 {v['duplicate']}</p></div>
    <div class="seg seg-o" style="width:{v['merged']*W:.0f}px; height:72px"><p class="seg-d">{v['merged']}</p></div>
    <div class="seg seg-r" style="width:{(v['wrong']+v['unsure'])*W:.0f}px; height:72px"><p class="seg-n">{v['wrong']+v['unsure']}</p></div>
  </div>
  <div class="gap"></div>
  <div class="grid4">
    <div class="q"><p class="strong">一致 69.8%</p><p class="small">実物の部品 1 種類だけを正しく指す。</p></div>
    <div class="q"><p class="strong">重複 16.4%</p><p class="small">実物は 1 部品なのに、表と裏などで 2 項目に分けた。</p></div>
    <div class="q"><p class="strong">まとめ 7.2%</p><p class="small">実物は 2 部品以上なのに、1 項目にした。</p></div>
    <div class="q-a"><p class="strong">誤り 6.1%・判断不能 0.5%</p><p class="small">実物にない部品 23 項目と、判断できない 2 項目。</p></div>
  </div>
  <div class="gap"></div>
  <div class="grid2">
    <div class="kpi"><p class="mid">83%</p><p class="small">画像 346 枚のうち、部品が主役として写っていた割合（287 枚）。58 枚は欠けや写り込みがあり、別の部品を写したのは 1 枚。</p></div>
    <div class="kpi"><p class="mid">31 項目中 10 項目</p><p class="small">写真に写らず、推測で書いた項目のうちの誤り。写真に写る項目では 346 項目中 13 項目にとどまる。</p></div>
  </div>''','条件 D。1 種類の AI が、分解した全部品の写真と照合して判定した')
off={'K1':88,'K2':139,'K3':107,'K4':108}; nm={'K1':'HGUC ガンダム','K2':'HGUC シャア専用ザクII','K3':'HG ガンダムエアリアル','K4':'HGCE エールストライクガンダム'}
rows='';to=te=tm=0
for k in off:
    e=sum(PK[k]['verdict'].values()); m=PK[k]['verdict']['single']+PK[k]['verdict']['merged']; to+=off[k];te+=e;tm+=m
    rows+=f'<tr><td>{nm[k]}</td><td class="n">{off[k]}</td><td class="n">{e}</td><td class="n">{m}</td><td class="n">{m/off[k]*100:.0f}%</td></tr>\n    '
assert (to,te,tm)==(442,377,290)
slide('whole',E3,'全部品で見ると: 載ったのは公式の部品番号の 7 割弱',f'''  <table class="tbl-l num">
    <tr><th style="width:604px">キット</th><th class="n" style="width:270px">公式の部品番号</th><th class="n" style="width:250px">生成した項目</th><th class="n" style="width:310px">実物と対応した項目</th><th class="n" style="width:230px">番号との比</th></tr>
    {rows}<tr class="r-hl"><td>合計</td><td class="n">{to}</td><td class="n">{te}</td><td class="n">{tm}</td><td class="n">{tm/to*100:.0f}%</td></tr>
  </table>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q-a"><p class="strong">91% は、主な 80 部品での数字</p><p class="small-d">採点に使った正解部品は、見分けやすい主要部品が中心。小さな関節やピンまで含めると、写真からの抜けは増える。</p></div>
    <div class="q"><p class="strong">66% は低めに出る目安</p><p class="small-d">公式は左右の部品に別の番号を付けるが、生成カタログは左右を 1 項目にまとめる。そのため実際の割合は、これより高いとみられる。</p></div>
  </div>''','公式の部品番号は、説明書の部品表の画像から AI が数えた（ポリキャップと不使用部品を除く）。対応した項目 = 一致 + まとめ')
ci=lambda lo,hi,p,c:f'<div class="ci-track"><div style="width:{lo*6.4:.0f}px; height:2px"></div><div class="ci-seg{c}" style="width:{(p-lo)*6.4-4:.0f}px"></div><div class="ci-dot{c if c!="-f" else ""}"></div><div class="ci-seg{c}" style="width:{(hi-p)*6.4-4:.0f}px"></div></div>'
slide('swap',E4,'実用テスト: 正解率は 76.3%、公式より 11 ポイント低い',f'''  <div class="cols">
    <div class="ci" style="flex:1">
      <div class="ci-head"><p class="hd" style="width:330px">使ったカタログ</p><p class="hd" style="width:640px">正解率と 95% 信頼区間（左端 0%、右端 100%）</p></div>
      <div class="ci-row"><p class="lab" style="width:330px">公式の部品写真（前回）</p>{ci(78.5,93.1,87.5,'-f')}<p class="val-b">87.5%</p></div>
      <div class="ci-row"><p class="lab-b" style="width:330px">写真から作ったカタログ</p>{ci(65.9,84.2,76.25,'-t')}<p class="val-b">76.3%</p></div>
      <div class="ci-row"><p class="lab" style="width:330px">製品名だけで書いた文章</p>{ci(42.9,64.3,53.75,'')}<p class="val-b">53.8%</p></div>
      <div class="gap-s"></div>
      <p class="strong">公式で解けた 70 問のうち、61 問は同じように解けた</p>
      <p class="small-d">解けなくなったのは 9 問で、新しく解けた問題はなかった。差は偶然とは考えにくい（p = 0.004）。写真のない文章だけのカタログは、27 問を失った。</p>
    </div>
    <div class="side">
      <div class="kpi"><p class="mid">5 問</p><p class="small">正解の部品を「カタログにない」と誤って退けた数。公式カタログでは 20 問。</p></div>
      <div class="kpi"><p class="mid">16 / 20</p><p class="small">カタログ外の部品を見抜いた数。公式カタログでは 20 / 20 だった。</p></div>
    </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">前回と同じ部品写真、同じ候補、同じ判定モデルで、カタログの中身だけを差し替えた。</p>''','登録済み 80 問の正解率。候補は前回の検索結果（最大 5 件）をそのまま使った。生成カタログにない部品は候補から外した')
def g(l,k,b=False):
    h,n,o=T['category'][k]; w=26
    return f'''    <div class="grp"><p class="lab-lb" style="width:300px">{l}</p><div class="grp-b"><div class="row"><div class="bar" style="width:{o*w}px"></div><p class="val">公式　{o} / {n}</p></div><div class="row"><div class="{'bar-t' if b else 'bar-f'}" style="width:{h*w}px"></div><p class="val-b">生成　{h} / {n}</p></div></div></div>'''
slide('bytype',E4,'種類別: 武器は公式と同点、差は内部フレームに集中した','''  <div class="cols">
  <div style="flex:1; display:flex; flex-direction:column; gap:26px">
'''+'\n'.join([g('武器・装備','weapon_equip'),g('外装（差し色）','armor_color'),g('外装（主要色）','armor_white'),g('内部フレーム','frame_gray',True)])+'''
  </div>
  <div class="side">
      <div class="kpi"><p class="mid">52 / 60</p><p class="small">内部フレームを除いた正解数。公式カタログの 55 / 60 に近い。</p></div>
      <div class="kpi"><p class="mid">16 → 9</p><p class="small">内部フレーム 20 個のうち、独立して載ったのは 16 個。そのうえで当てられたのは 9 問だけだった。</p></div>
  </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">名前は載っていても、部品の全体が写った画像がなければ、単体の部品と照合しにくい。</p>''','登録済み 80 問を種類ごとに 20 問ずつ集計。灰色が公式カタログ、濃い色と赤が生成カタログ')
slide('failures',E4,'失敗の理由: 隠れる、裏が写らない、画像がない',f'''  <div class="grid3">
    <div class="pr"><img src="/_blob/{B['f51']}" alt="左は単体のエアリアル腹部フレーム、右は完成品の写真で腰の隙間から細く見える部分だけの画像" style="width:512px; height:240px"><p class="strong">隙間からしか見えない</p><p class="small-d">左が問題の部品、右がカタログの画像。腹部フレームは、完成品では腰の隙間に細く見えるだけ。形の手がかりが残らない。</p></div>
    <div class="pr"><img src="/_blob/{B['f01']}" alt="左は足裏部品の内側、右は完成品の写真に写った足裏の外側" style="width:512px; height:240px"><p class="strong">裏側が写らない</p><p class="small-d">問題は足裏部品の内側、カタログは外側の画像。同じ部品でも模様が違い、別キットのつま先を選んだ。</p></div>
    <div class="pr"><div class="pr-n"><img src="/_blob/{B['f33']}" alt="単体のザク すね内部フレーム" style="width:250px; height:240px"><div class="none"><p class="small-d">カタログの画像なし</p></div></div><p class="strong">推測なので画像がない</p><p class="small-d">すねの骨組みは外から見えず、AI は「縦長の骨組み」と文で推測した。実物は扇形で、文とも合わない。</p></div>
  </div>
  <div class="spacer"></div>
  <p class="lead">3 つとも写真に写っていないことが原因で、AI を賢くするだけでは直りにくい。</p>''','公式カタログでは解けて、生成カタログでは解けなかった 9 問からの例')
slide('confidence',E4,'確信度: 0.80 以上なら、登録済みの部品は 51 問中 49 問正解','''  <div class="cols">
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">AI が申告した確信度と正解数（登録済み 80 問）</p>
      <div class="chart-l">
        <div class="row-l"><p class="lab-lb" style="width:260px">0.80 以上</p><div class="stack"><div class="bl-f" style="width:490px"></div><div class="bl" style="width:20px"></div></div><p class="val-b">51 問中 49 問正解</p></div>
        <div class="row-l"><p class="lab-l" style="width:260px">0.60〜0.79</p><div class="stack"><div class="bl-f" style="width:90px"></div><div class="bl" style="width:50px"></div></div><p class="val">14 問中 9 問正解</p></div>
        <div class="row-l"><p class="lab-l" style="width:260px">0.60 未満</p><div class="stack"><div class="bl-f" style="width:30px"></div><div class="bl" style="width:120px"></div></div><p class="val">15 問中 3 問正解</p></div>
      </div>
      <p class="small-d">不正解 19 問のうち 17 問は、確信度 0.80 未満に集まった。迷った回答だけを人に回せば、手間を抑えながら誤りを減らせる。</p>
    </div>
    <div class="side">
      <div class="kpi"><p class="mid">6 割</p><p class="small">登録済みの問題のうち、確信度 0.80 以上で確定できる割合（51 / 80）。</p></div>
      <div class="kpi"><p class="mid-a">2 問</p><p class="small">カタログ外の 20 問のうち、0.80 以上で誤って受け入れた数。白い装甲と盾の裏板で起きた。</p></div>
    </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">確信度による振り分けは有効だが、カタログにない部品が混ざる場面では、自動確定を控えめにする。</p>''','写真から作ったカタログ（条件 D）での結果。濃い棒が正解、灰色の棒が不正解')
slide('cost',E4,'費用: 1 キット約 4 分・100 円弱、軽量モデルは粗くなる','''  <table class="tbl-l num">
    <tr><th style="width:664px">指標（材料は同じ写真 14 枚＋製品名）</th><th class="n" style="width:500px">Opus 5.6（条件 D）</th><th class="n" style="width:500px">Sonnet 5.6（条件 S）</th></tr>
    <tr class="r-hl"><td>独立した 1 項目として載った部品</td><td class="n">73 / 80</td><td class="n">64 / 80</td></tr>
    <tr><td>ほかの部品とまとめて載った部品</td><td class="n">5</td><td class="n">13</td></tr>
    <tr><td>載らなかった部品</td><td class="n">2</td><td class="n">3</td></tr>
    <tr><td>生成した項目の数（4 キット計）</td><td class="n">377</td><td class="n">290</td></tr>
    <tr><td>1 キットあたりの時間</td><td class="n">約 4 分</td><td class="n">約 50 秒</td></tr>
    <tr><td>1 キットあたりの費用（試算）</td><td class="n">約 97 円</td><td class="n">約 20 円</td></tr>
  </table>
  <div class="spacer"></div>
  <p class="lead">見落としの数はほぼ同じ。Sonnet は部品を大きくまとめがちで、単体の部品を引き当てる用途には Opus が向く。</p>''','費用 = 入力 26,000 トークン（仮定）と実測の出力トークンを前回と同じ公開単価で換算、150 円/ドル')
hy=T['category']['weapon_equip'][0]+T['category']['armor_color'][0]+T['category']['armor_white'][0]+T['category']['frame_gray'][2]; assert hy==67
slide('recommend',E5,'推奨: 外から見える部品は写真で作り、骨組みは補う','''  <div class="flow">
    <div class="step"><p class="step-no">STEP 1</p><p class="strong">14 枚ほど撮る</p><p class="small">前後と斜めの全身、寄り、武器、足裏と盾の裏。関節を曲げた写真も入れる。</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step-k"><p class="step-no-k">STEP 2</p><p class="strong-k">Opus で一覧を作る</p><p class="small-k">1 キット約 4 分。外装と武器の項目は、そのまま下書きに使える。</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step"><p class="step-no">STEP 3</p><p class="strong">骨組みを補う</p><p class="small">推測の項目と内部フレームは、説明書の部品表かランナーの写真に差し替える。</p></div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step"><p class="step-no">STEP 4</p><p class="strong">人が確かめる</p><p class="small">重複、まとめすぎ、誤りを直す。377 項目中 114 項目が見直しの対象だった。</p></div>
  </div>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q-a"><p class="mid-a">76.3% → 83.8%</p><p class="small-d">内部フレームだけ公式の部品写真に替えた場合の試算（67 / 80）。公式カタログの 87.5% に近づく。今回の 2 つの結果を組み合わせた計算で、通しでは試していない。</p></div>
    <div class="q"><p class="mid">写真だけで進めてよい場合</p><p class="small-d">外装と武器だけを扱う用途、部品表が手に入らない古い製品の下書き。完全な部品表の代わりにはならない。</p></div>
  </div>''','見直しの対象 = 重複 62 + まとめ 27 + 誤り 23 + 判断不能 2')
slide('limits',E5,'限界: 有名な 4 キットでの結果で、採点も AI が行った','''  <div class="grid2">
    <div class="q"><p class="strong">AI が知っている製品である</p><p class="body">製品名だけで 67.5% が載った。知名度の低い製品や発売直後の製品では、成績が下がる可能性がある。</p></div>
    <div class="q"><p class="strong">採点役も AI である</p><p class="body">載ったかどうかは 2 種類の AI で確かめたが、正しさの採点は 1 種類だけ。人による確認はまだ行っていない。</p></div>
    <div class="q"><p class="strong">候補の検索は試していない</p><p class="body">実用テストの候補は、公式の写真で検索した前回の結果を使った。生成した画像で検索すると、さらに下がりうる。</p></div>
    <div class="q"><p class="strong">1 回ずつの結果である</p><p class="body">各条件は 1 回だけ作らせた。実行ごとの揺れは測っていない。写真も、きれいに撮られた公開レビューのもの。</p></div>
  </div>''','問題は 80 問で、76.3% の 95% 信頼区間は 65.9〜84.2%')
slide('next',E5,'次の一手: 補い方を試し、知られていない製品で確かめる','''  <div class="grid3">
    <div class="q-a"><p class="mid-a">1</p><p class="strong">説明書を足して通しで測る</p><p class="body">組み立て図や部品表の写真を加えて作り直し、試算の 83.8% に届くかを確かめる。</p></div>
    <div class="q"><p class="mid">2</p><p class="strong">知名度の低い製品で試す</p><p class="body">AI の知識に頼れない製品で、写真だけの力を測る。新製品や他社製のキットが候補になる。</p></div>
    <div class="q"><p class="mid">3</p><p class="strong">自分で撮った写真で試す</p><p class="body">スマートフォンの写真で作り、生成した画像での検索まで含めて測る。</p></div>
  </div>
  <div class="spacer"></div>
  <p class="lead">最初に 1 を行う。差の 9 問のうち 6 問が内部フレームなので、効果が最も大きい。</p>''')
kits=['K1','K2','K3','K4']; cats=[('armor_white','主要色'),('armor_color','差し色'),('frame_gray','フレーム'),('weapon_equip','武器')]
lab={'A':'A　製品名だけ','B':'B　写真 3 枚','C':'C　写真 14 枚','D':'D　14 枚＋製品名','S':'S　D と同じ・Sonnet'}
hd=''.join(f'<th class="n nw">{x}</th>' for x in ['1 項目','まとめ','なし','95% 区間','別採点','ガンダム','ザク','エアリアル','ストライク']+[c for _,c in cats])
rows=''
for r in 'ABCDS':
    c=CV[r]; a=c['all']; rows+=f'<tr{" class=\"r-hl\"" if r=="D" else ""}><td class="nw">{lab[r]}</td><td class="n">{a["exact"]}</td><td class="n">{a["group"]}</td><td class="n">{a["none"]}</td><td class="n nw">{a["exact_ci"][0]:.0f}–{a["exact_ci"][1]:.0f}%</td><td class="n">{R["coverage"]["sonnet"][r]["all"]["exact"]}</td>'+''.join(f'<td class="n">{c[k]["exact"]}</td>' for k in kits)+''.join(f'<td class="n">{c[k]["exact"]}</td>' for k,_ in cats)+'</tr>\n    '
en=R['entries']; rows2=''
for r in 'ABCDS':
    rows2+=f'<tr{" class=\"r-hl\"" if r=="D" else ""}><td class="nw">{lab[r]}</td>'+''.join(f'<td class="n">{en[r][k]["n"]}</td>' for k in kits)+f'<td class="n">{sum(en[r][k]["n"] for k in kits)}</td><td class="n">{sum(en[r][k]["visible"] for k in kits)}</td><td class="n">{sum(en[r][k]["n"]-en[r][k]["visible"] for k in kits)}</td></tr>\n    '
slide('apx-coverage',E6,'付録: 条件ごとの網羅性と項目数',f'''  <table class="tbl num">
    <tr><th>条件</th>{hd}</tr>
    {rows}</table>
  <div class="gap"></div>
  <table class="tbl num" style="width:1300px">
    <tr><th>条件</th><th class="n">ガンダム</th><th class="n">ザク</th><th class="n">エアリアル</th><th class="n">ストライク</th><th class="n">項目の合計</th><th class="n">写真あり</th><th class="n">推測</th></tr>
    {rows2}</table>''','上の表は正解部品の数（全体 80、キット別と種類別は各 20）。「別採点」は Sonnet 5.6 が採点した「1 項目」の数。下の表は生成した項目の数')
lost=[('足裏ソール','ストライク','外装','一部','0.70','別キット（ガンダム）の足裏'),('足裏ソール','ガンダム','外装','はっきり','0.60','別キット（ストライク）のつま先'),('ふくらはぎ外側装甲','ザク','外装','はっきり','0.55','同じキットの太もも'),('膝関節サイドディスク','ガンダム','フレーム','一部','0.12','カタログに項目がない'),('太もも内部関節プレート','ストライク','フレーム','一部','0.25','カタログに項目がない'),('すね内部フレーム','ザク','フレーム','一部','0.18','項目は文だけで、画像がない'),('胴体コアのブロック','エアリアル','フレーム','写らない','0.68','項目は文だけで、画像がない'),('腹部・腰部フレーム','エアリアル','フレーム','一部','0.18','隙間から見える細い部分の画像だけ'),('バックパック内部ベース','エアリアル','フレーム','一部','0.28','中央の 1 か所だけが写った画像')]
slide('apx-lost',E6,'付録: 公式では解けて、生成カタログで落とした 9 問','''  <table class="tbl-l">
    <tr><th style="width:400px">部品</th><th style="width:200px">キット</th><th style="width:170px">種類</th><th style="width:180px">写り方</th><th class="n" style="width:140px">確信度</th><th style="width:574px">選んだ答え、または理由</th></tr>
    '''+'\n    '.join('<tr>'+''.join(f'<td{" class=\"n\"" if i==4 else ""}>{x}</td>' for i,x in enumerate(r))+'</tr>' for r in lost)+'''
  </table>''','写り方は、完成品の写真での見え方。確信度は、判定モデルが選んだ答えに付けた値')
css=SRC.read_text()+'''
/* additions for this deck */
.gap-s{height:20px;flex:none}
.im{object-fit:contain;object-position:left center}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:28px 28px}
.card{background:#ebe8df;padding:20px;display:flex;align-items:flex-start;gap:20px}
.card img{flex:none;object-fit:contain}
.card-t{flex:1;display:flex;flex-direction:column;gap:4px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:24px 32px}
.pr{display:flex;flex-direction:column;gap:12px}
.pr-n{display:flex;gap:12px}
.none{width:250px;height:240px;box-sizing:border-box;border:3px solid #a9adb6;display:flex;align-items:center;justify-content:center}
.seg-r{background:#c23a1e}
.grp{display:flex;align-items:center;gap:20px}
.grp-b{display:flex;flex-direction:column;gap:4px}
.tbl .n{text-align:right}
.tbl-l .n{text-align:right}
.tbl-l td{padding:6px 14px}
.tbl-l th{padding:6px 14px}
'''
order=['cover','summary','question','method','inputs','catalog','pairs','coverage','where','quality','whole','swap','bytype','failures','confidence','cost','recommend','limits','next','apx-coverage','apx-lost']
assert set(order)==set(S)
idx={"v":5,"createdOnFiles":{"v":1,"at":"2026-12-23T05:22:57Z"},"lists":"css","format":{"v":1,"shared":["project/deck.css"]},"title":"完成品の写真から部品カタログは作れるか — ガンプラ画像特定 追加検証","cover":"cover","order":order,
"sections":{"s1":{"description":"結論: 外装と武器は作れるが、内部フレームは写真だけでは足りない。","start":"cover"},"s2":{"description":"検証の進め方: 5 通りの条件と 3 つの採点。","start":"method"},"s3":{"description":"作れたか: 実例、網羅性、正しさを順に見る。","start":"catalog"},"s4":{"description":"使えるか: 前回と同じ 100 問で公式カタログと比べる。","start":"swap"},"s5":{"description":"提案: 推奨する作り方、限界、次の一手。","start":"recommend"},"s6":{"description":"付録: 条件別の数値と、落とした 9 問。","start":"apx-coverage"}},
"faces":{"inter":{"family":"Inter","href":"https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"},"noto-sans-jp":{"family":"Noto Sans JP","href":"https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;700&display=swap"}},"designSystems":[]}
(D/'deck.css').write_text(css); (D/'deck.json').write_text(json.dumps(idx,ensure_ascii=False))
for k,h in S.items(): (D/'slides'/f'{k}.html').write_text(h)
print(len(S),'slides')
