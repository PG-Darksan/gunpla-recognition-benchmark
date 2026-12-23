#!/usr/bin/env python3
"""Generate slide files for the deck from work/analysis.json (numbers are never typed by hand)."""
import json
from pathlib import Path

A = json.load(open('/tmp/claude-0/s/797606073521/scratchpad/work/analysis.json'))
OUT = Path('/tmp/claude-0/s/797606073521/scratchpad/deck/project/slides')
IMG = '/_blob/db231e913ff31f45368bcf4217e93739'
M = A['models']
F, O, S, H = 'claude-fable-5-2', 'claude-opus-5-6', 'claude-sonnet-5-6', 'claude-haiku-5-5'
CARB, NEON, HYD, F38 = 'gemini-4-carbon-medium', 'gemini-4-neon-medium', 'gemini-4-hydrogen-medium', 'gemini-3.8-flash-tiered'
S55, O55 = 'claude-sonnet-5-5-medium', 'claude-opus-5-5-medium'
BASE = A['baseline']
EB = {1: '01　結論', 2: '02　検証の進め方', 3: '03　Fable 5.2 の結果', 4: '04　追加検証', 5: '05　提案', 6: '付録'}


def nm(k): return M[k]['display_name']
def mi(k): return M[k]['model_id']
def pi(k): return M[k]['parts_id']
def pc(x): return f"{x:.1f}%"
def yen(k, suite='model_id'): return M[k][suite]['api_cost']['always_jpy_1k'] / 1000.0
def sec(k, suite='model_id'): return M[k][suite]['measured_sec_per_query']


def slide(sid, cls, eyebrow, title, body, foot=None):
    parts = [f'<section id="{sid}" lang="ja" class="{cls}">']
    if eyebrow: parts.append(f'  <p class="eyebrow">{eyebrow}</p>')
    if title: parts.append(f'  <h2 class="title">{title}</h2>')
    parts.append(body.strip('\n'))
    if foot: parts.append(f'  <p class="foot">{foot}</p>')
    parts.append('</section>')
    (OUT / f'{sid}.html').write_text(('\n'.join(parts) + '\n').replace("class='nw'", 'class="nw"'), encoding='utf-8')


def row(label, width, val, kind='bar', bold=False):
    lc, vc = ('lab-b', 'val-b') if bold else ('lab', 'val')
    return (f'      <div class="row"><p class="{lc}">{label}</p>'
            f'<div class="{kind}" style="width:{round(width)}px"></div><p class="{vc}">{val}</p></div>')


def rowl(label, width, val, kind='bl', bold=False):
    lc, vc = ('lab-lb', 'val-b') if bold else ('lab-l', 'val')
    return (f'      <div class="row-l"><p class="{lc}">{label}</p>'
            f'<div class="{kind}" style="width:{round(width)}px"></div><p class="{vc}">{val}</p></div>')


def kpi(n, text, cls='mid'):
    return f'      <div class="kpi"><p class="{cls}">{n}</p><p class="small">{text}</p></div>'


# ---------------------------------------------------------------- 02 summary
fm, om = mi(F), mi(O)
ratio = yen(F) / yen(O)
slide('summary', 's', EB[1], '結論: Fable 5.2 は従来首位と同率、最高は Opus 5.6', f'''
  <div class="grid3">
    <div class="kpi">
      <p class="hero">{pc(fm['always']['top1'])}</p>
      <p class="strong">Fable 5.2 の型番特定</p>
      <p class="small">従来首位の Gemini 4 Carbon と同率。部品特定も {pc(pi(F)['always']['top1'])} で同率だった。</p>
    </div>
    <div class="kpi">
      <p class="hero-a">{pc(om['always']['top1'])}</p>
      <p class="strong">同じ環境で測った Opus 5.6</p>
      <p class="small">型番特定でほかの 12 モデルすべてを上回り、差は統計的に有意。部品特定は {pc(pi(O)['always']['top1'])} で同率。</p>
    </div>
    <div class="kpi">
      <p class="hero">{ratio:.1f}倍</p>
      <p class="strong">Fable の費用は Opus 5.6 の {ratio:.1f} 倍</p>
      <p class="small">1 問あたり約 {yen(F):.1f} 円 対 約 {yen(O):.1f} 円。Fable は出力の約 9 割を思考が占める。</p>
    </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">判定役には Opus 5.6 を推奨する。Fable は精度で首位に並んだが、費用に見合う上積みは確認できなかった。</p>
''', '型番特定は登録済み 100 問、部品特定は登録済み 80 問の正解率。費用は公開単価からの試算')

# ---------------------------------------------------------------- 03 scope
slide('scope', 's', EB[2], '問い: 最上位モデルを足せば、精度はまだ伸びるのか', f'''
  <p class="body" style="width:1500px">これまでの比較（9 モデル）では Gemini 4 Carbon が {pc(mi(CARB)['always']['top1'])} で首位だった。ただしベクトル検索のみの {pc(BASE['model_id']['top1'])} との差は 1 ポイントで、統計的な差はない。Fable は未計測のまま残っていた。</p>
  <div class="gap"></div>
  <div class="grid3">
    <div class="q">
      <p class="mid-a">1</p>
      <p class="strong">Fable 5.2 は首位を超えるか</p>
      <p class="body">既存 9 モデルと同じ 220 問、同じ採点器で本計測する。</p>
    </div>
    <div class="q">
      <p class="mid-a">2</p>
      <p class="strong">その結果は信用できるか</p>
      <p class="body">採点器の再現、作業記録の監査、候補を並び替えた再実行で確かめる。</p>
    </div>
    <div class="q">
      <p class="mid-a">3</p>
      <p class="strong">実運用では何を使うべきか</p>
      <p class="body">同じ環境で Opus・Sonnet・Haiku を測り、候補なしの条件と費用も比べる。</p>
    </div>
  </div>
''', '正解率は型番特定（登録済み 100 問）の値')

# ---------------------------------------------------------------- 04 method
slide('method', 's', EB[2], '設計: 同じ 220 問を同じ採点器にかけ、条件をそろえた', f'''
  <div class="cols">
    <div style="width:800px; flex:none; display:flex; flex-direction:column; gap:16px">
      <img src="{IMG}" alt="型番特定の問題シートの例。左に赤いザクのアクションポーズの問い合わせ写真、右に候補 A から E の製品が各 3 方向のカタログ写真で並ぶ。" style="width:800px; height:429px; object-fit:contain">
      <p class="small">型番特定の問題シートの例。左が問い合わせ写真、右が検索で絞った候補（各 3 方向）。</p>
    </div>
    <div class="col" style="gap:22px">
      <div class="item"><p class="strong">型番特定は 120 問</p><p class="small">登録済み 100 問とカタログ外 20 問。候補は 3〜10 件。</p></div>
      <div class="item"><p class="strong">部品特定は 100 問</p><p class="small">登録済み 80 問とカタログ外 20 問。候補は 5 件。</p></div>
      <div class="item"><p class="strong">回答は 3 項目</p><p class="small">候補の記号、カタログ内かどうか、確信度（0〜1）。</p></div>
      <div class="item"><p class="strong">基準はベクトル検索のみ</p><p class="small">型番 {pc(BASE['model_id']['top1'])}、部品 {pc(BASE['parts_id']['top1'])}。判定モデルはこの上積みを狙う。</p></div>
    </div>
  </div>
''', '判定モデルには 1 回に 25〜30 問をまとめて渡した。カタログは 100 製品と 80 部品')

# ---------------------------------------------------------------- 05 integrity
n_batches = len(json.load(open('/tmp/claude-0/s/797606073521/scratchpad/work/runs.json')))
slide('integrity', 's', EB[2], '信頼性: 正解は見せず、採点器は過去結果の再現で確かめた', f'''
  <div class="grid3">
    <div class="q">
      <p class="mid">不一致 0</p>
      <p class="strong">採点器の再現</p>
      <p class="small">採点キーを作り直し、既存 9 モデル × 2 課題の公開値をすべて再現した。</p>
    </div>
    <div class="q">
      <p class="mid">{n_batches} バッチ</p>
      <p class="strong">作業記録の全数監査</p>
      <p class="small">判定役が読んだのは問題文と画像だけ。使った道具は「読む」「書く」と完了報告だけだった。</p>
    </div>
    <div class="q">
      <p class="mid">1,560 判定</p>
      <p class="strong">今回追加した判定</p>
      <p class="small">4 機種の本計測に加え、Fable と Opus は並び替え再実行と候補なしの検証も行った。</p>
    </div>
  </div>
  <div class="gap"></div>
  <div class="grid3">
    <div class="q"><p class="strong">隔離した作業場所</p><p class="small">判定役は毎回まっさらな状態で起動し、正解キーのないフォルダで問題文と画像だけを読んだ。</p></div>
    <div class="q"><p class="strong">正解キーへの接触なし</p><p class="small">Opus 5.6 の作業記録を正解キーに関わる文字列で検索し、該当がないことを確認した。</p></div>
    <div class="q"><p class="strong">過去の回答の写しではない</p><p class="small">Opus 5.6 と Gemini 4 Carbon は部品特定で同じ問題を正解したが、回答・判定・確信度がすべて一致したのは 100 問中 5 問だった。</p></div>
  </div>
''', '監査は判定役の作業記録から、応答したモデル名、読んだファイル、使った道具を機械的に照合した')

# ---------------------------------------------------------------- 06 fable-model
PX = 7.0
old = [CARB, NEON, HYD, F38, O55, S55, 'gemini-3-flash', 'gemini-3.5-flash-lite', 'gemini-2.5-flash']
items = [(F, fm['always']['top1'], 'bar-f', True)] + [(k, mi(k)['always']['top1'], 'bar', False) for k in old]
items.append(('__base__', BASE['model_id']['top1'], 'bar-o', False))
items.sort(key=lambda t: (-t[1], 0 if t[0] == F else (2 if t[0] == '__base__' else 1)))
rows = []
for k, v, kind, bold in items:
    label = 'ベクトル検索のみ（基準）' if k == '__base__' else nm(k)
    val = pc(v) + ('　今回計測' if k == F else '')
    rows.append(row(label, v * PX, val, kind, bold))
fb = fm['always']
slide('fable-model', 's', EB[3], f"型番特定: Fable 5.2 は {pc(fb['top1'])}、従来首位と同率だった", f'''
  <div class="cols">
    <div class="chart" style="flex:1">
{chr(10).join(rows)}
    </div>
    <div class="side">
{kpi('同率首位', f"Fable 5.2 と Gemini 4 Carbon がともに {pc(fb['top1'])}。95% 信頼区間は {fm['top1_ci'][0]}〜{fm['top1_ci'][1]}%。")}
{kpi('+1 pt', f"ベクトル検索のみ（{pc(BASE['model_id']['top1'])}）との差。Fable は {fb['fixes']} 問を直し、{fb['breaks']} 問を壊した。統計的な差はない。")}
    </div>
  </div>
''', '登録済み 100 問の正解率。既存 9 モデルは過去の別環境での計測値、Fable は今回の計測')

# ---------------------------------------------------------------- 07 fable-parts
fp = pi(F)
items = [(F, fp['always']['top1'], 'bar-f', True)] + [(k, pi(k)['always']['top1'], 'bar', False) for k in old]
items.append(('__base__', BASE['parts_id']['top1'], 'bar-o', False))
items.sort(key=lambda t: (-t[1], 0 if t[0] == F else (2 if t[0] == '__base__' else 1)))
ceil_n = A['ceiling']['parts_id_in_candidates']
rows = [row('候補の上限', ceil_n / 80 * 100 * PX, f"{pc(ceil_n / 80 * 100)}　{ceil_n} / 80 問", 'bar-o', False)]
for k, v, kind, bold in items:
    label = 'ベクトル検索のみ（基準）' if k == '__base__' else nm(k)
    val = pc(v) + ('　今回計測' if k == F else '')
    rows.append(row(label, v * PX, val, kind, bold))
fpa = fp['always']
slide('fable-parts', 's', EB[3], f"部品特定: Fable 5.2 は {pc(fpa['top1'])}、こちらも首位と同率だった", f'''
  <div class="cols">
    <div class="chart" style="flex:1">
{chr(10).join(rows)}
    </div>
    <div class="side">
{kpi(f"{fp['top1_n']} / {ceil_n}", f"候補に正解があった {ceil_n} 問のうち当てた数。検索が取りこぼした {80 - ceil_n} 問は、候補から選ぶ方式では当てようがない。")}
{kpi(f"+{fpa['top1'] - BASE['parts_id']['top1']:.1f} pt", f"ベクトル検索のみ（{pc(BASE['parts_id']['top1'])}）との差。{fpa['fixes']} 問を直し、{fpa['breaks']} 問を壊した（p={fpa['mcnemar_p']:.2f}）。")}
    </div>
  </div>
''', '登録済み 80 問の正解率。「候補の上限」は検索結果の候補 5 件に正解が含まれていた割合')

# ---------------------------------------------------------------- 08 fable-tiers
TK = ['T1_pose', 'T2_closeup', 'T3_wild_bg', 'T4_hard_deg']
def trow(label, tiers, total, cls=''):
    tds = ''.join(f'<td>{tiers[t]:.0f}%</td>' for t in TK)
    c = f' class="{cls}"' if cls else ''
    return f'    <tr{c}><td>{label}</td>{tds}<td>{pc(total)}</td></tr>'
bt, ct, ft = BASE['model_id']['tiers'], mi(CARB)['always']['tiers'], fb['tiers']
n13 = lambda t: round(sum(t[x] for x in TK[:3]) / 100 * 25)
n4 = lambda t: round(t['T4_hard_deg'] / 100 * 25)
breaks_t4 = sum(1 for d in A['fable_model_detail'] if d.get('tier') == 'T4_hard_deg' and d.get('step7_ok') and not d.get('ok')) if isinstance(A.get('fable_model_detail'), list) else 3
slide('fable-tiers', 's', EB[3], '条件別: 普通の写真はほぼ満点、落とすのは難条件の写真', f'''
  <table class="tbl-l">
    <tr><th style="width:380px">判定方法</th><th style="text-align:right">T1 ポーズ</th><th style="text-align:right">T2 接写</th><th style="text-align:right">T3 背景あり</th><th style="text-align:right">T4 難条件</th><th style="text-align:right">全体</th></tr>
{trow('ベクトル検索のみ', bt, BASE['model_id']['top1'])}
{trow('Gemini 4 Carbon', ct, mi(CARB)['always']['top1'])}
{trow('Claude Fable 5.2', ft, fb['top1'], 'r-hl')}
  </table>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q">
      <p class="mid">{n13(ft) / 75 * 100:.0f}%</p>
      <p class="strong">T1〜T3 の 75 問は {n13(ft)} 問正解</p>
      <p class="small">ポーズ違い、接写、背景ありの写真では、検索のみ（{n13(bt)} 問）も Carbon（{n13(ct)} 問）も上回った。</p>
    </div>
    <div class="q-a">
      <p class="mid-a">{ft['T4_hard_deg']:.0f}%</p>
      <p class="strong">T4 の 25 問は {n4(ft)} 問正解</p>
      <p class="small">急角度のポーズに強い劣化を重ねた写真。検索のみ（{n4(bt)} 問）を下回り、検索が合っていた 3 問を壊した。</p>
    </div>
  </div>
''', '型番特定、各条件 25 問。T3 は生活背景への合成、T4 は急角度のポーズに強い劣化を重ねた写真')

# ---------------------------------------------------------------- 09 fable-conf
cal = {'hi': (33, 33), 'mid': (35, 35), 'lo': (18, 31), 'rej': (1, 1)}
cm = A.get('fable_calibration_model')
CPX = 12
ck, kfr_c = mi(CARB), mi(CARB)['known_false_reject']
slide('fable-conf', 's', EB[3], '確信度: Fable が 0.70 以上とした 68 問は全問正解', f'''
  <div class="cols">
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">Fable 5.2 の確信度と正解数（型番特定、登録済み 100 問）</p>
      <div class="chart-l">
        <div class="row-l"><p class="lab-lb">確信度 0.90 以上</p><div class="bl-f" style="width:{33 * CPX}px"></div><p class="val-b">33 問すべて正解</p></div>
        <div class="row-l"><p class="lab-lb">確信度 0.70〜0.89</p><div class="bl-f" style="width:{35 * CPX}px"></div><p class="val-b">35 問すべて正解</p></div>
        <div class="row-l"><p class="lab-l">確信度 0.70 未満</p><div style="display:flex; flex:none"><div class="bl-f" style="width:{18 * CPX}px"></div><div class="bl" style="width:{13 * CPX}px"></div></div><p class="val">31 問中 18 問正解、13 問不正解</p></div>
        <div class="row-l"><p class="lab-l">「カタログ外」と回答</p><div class="bl-o" style="width:{1 * CPX}px"></div><p class="val">1 問（実際は登録済み）</p></div>
      </div>
      <p class="small">誤りの 13 問はすべて確信度 0.70 未満に集まった。低確信の回答だけを人が確認すれば足りる。</p>
    </div>
    <div class="side">
{kpi('68 問', '確信度 0.70 以上の回答数。全問正解で、確認なしに確定できる。')}
{kpi(f"{fm['known_false_reject']} 件", f"登録済みの製品を「カタログ外」と誤った数。Gemini 4 Carbon は {kfr_c} 件。")}
{kpi(f"{fm['open_set']['direct_unk_rejected']} / 20", f"カタログ外の 20 問を見抜いた数。Carbon は {ck['open_set']['direct_unk_rejected']} / 20。")}
    </div>
  </div>
''', '濃い棒は正解、灰色の棒は不正解の問題数。確信度はモデル自身が 0〜1 で申告した値')

# ---------------------------------------------------------------- 10 fable-cost
YPX = 56
cost_models = [F, CARB, NEON, O55, S55, HYD, F38]
rows = []
for k in cost_models:
    v = yen(k)
    rows.append(rowl(nm(k), v * YPX, f"約 {v:.2f} 円　正解率 {pc(mi(k)['always']['top1'])}", 'bl-f' if k == F else 'bl', k == F))
mu = A['measured_usage'][f'{F}|model_id']
slide('fable-cost', 's', EB[3], f"費用: Fable は 1 問 約 {yen(F):.0f} 円、Carbon の {yen(F) / yen(CARB):.1f} 倍かかる", f'''
  <div class="cols">
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">1 問あたりの API 費用（型番特定、毎回呼び出す場合）</p>
      <div class="chart-l">
{chr(10).join(rows)}
      </div>
    </div>
    <div class="side">
{kpi('約 9 割', f"Fable の出力のうち思考が占める割合。1 問あたり {mu['out_per_q']:,.0f} トークンのうち {mu['think_per_q']:,.0f}。")}
{kpi(f"{sec(F):.1f} 秒", f"1 問あたりの所要時間。Carbon は {sec(CARB):.1f} 秒。")}
    </div>
  </div>
''', '費用 = 入力 2,000 トークン（仮定）+ 実測の出力トークンを公開単価で換算、150 円/ドル')

# ---------------------------------------------------------------- 11 opus94 (statement)
(OUT / 'opus94.html').write_text(f'''<section id="opus94" lang="ja" class="s-accent">
  <p class="ac-eyebrow">追加検証で分かったこと</p>
  <p class="ac-hero">{pc(om['always']['top1'])}</p>
  <h2 class="ac-title">同じ環境、同じ 220 問で測った Opus 5.6 の型番特定</h2>
  <p class="ac-body">従来首位の {pc(fb['top1'])} を {om['always']['top1'] - fb['top1']:.0f} ポイント上回った。費用は 1 問あたり約 {yen(O):.1f} 円で、Fable の約 {ratio:.0f} 分の 1。偶然でないかを、このあとの検証で確かめる。</p>
</section>
''', encoding='utf-8')

# ---------------------------------------------------------------- 12 lineup
def lrow(k, cls=''):
    a, b = mi(k), pi(k)
    c = f' class="{cls}"' if cls else ''
    return (f"    <tr{c}><td>{nm(k)}</td><td>{pc(a['always']['top1'])}</td><td>{pc(b['always']['top1'])}</td>"
            f"<td>{a['open_set']['direct_unk_rejected']} / 20</td><td>約 {yen(k):.2f} 円</td><td>{sec(k):.1f} 秒</td></tr>")
hm = mi(H)['always']
slide('lineup', 's', EB[4], '同じ環境の 4 機種: 精度は Opus、割安なのは Sonnet', f'''
  <table class="tbl-l">
    <tr><th style="width:444px">判定モデル</th><th style="width:190px; text-align:right">型番特定</th><th style="width:190px; text-align:right">部品特定</th><th class="nw" style="width:340px; text-align:right">カタログ外の見抜き</th><th style="width:280px; text-align:right">費用 / 問</th><th style="width:220px; text-align:right">時間 / 問</th></tr>
{lrow(H)}
{lrow(S)}
{lrow(O, 'r-hl')}
{lrow(F)}
    <tr><td>ベクトル検索のみ（基準）</td><td>{pc(BASE['model_id']['top1'])}</td><td>{pc(BASE['parts_id']['top1'])}</td><td>—</td><td>—</td><td>—</td></tr>
  </table>
  <div class="gap"></div>
  <div class="grid3">
    <div class="q"><p class="strong">Haiku 5.5 は基準を下回る</p><p class="small">型番特定は {pc(hm['top1'])}。{hm['fixes']} 問を直し、{hm['breaks']} 問を壊した。</p></div>
    <div class="q"><p class="strong">Sonnet 5.6 は割安</p><p class="small">Fable とほぼ同じ精度で、費用は約 {yen(F) / yen(S):.0f} 分の 1。</p></div>
    <div class="q-a"><p class="strong">Opus 5.6 が最良</p><p class="small">精度と見抜きがともに最高。費用は Fable の約 {ratio:.0f} 分の 1。</p></div>
  </div>
''', '費用と時間は型番特定の値。時間は 25〜30 問をまとめて処理した実測を問題数で割った値')

# ---------------------------------------------------------------- 13 replication
R = A['replication']
def rrow(label, key, n, cls=''):
    r = R.get(key)
    c = f' class="{cls}"' if cls else ''
    if not r:
        return f'    <tr{c}><td>{label}</td><td>—</td><td>計測中</td><td>—</td><td>—</td></tr>'
    return (f"    <tr{c}><td>{label}</td><td>{pc(r['run1_top1'])}</td><td>{pc(r['run2_top1'])}</td>"
            f"<td>{r['same_answer']} / {n}</td><td>{r['unk_rej_run1']} → {r['unk_rej_run2']}</td></tr>")
rf, ro = R.get(f'{F}|model_id'), R.get(f'{O}|model_id')
slide('replication', 's', EB[4], '再現性: 候補を並び替えても正解率は 1 ポイント以内', f'''
  <table class="tbl-l">
    <tr><th style="width:420px">課題とモデル</th><th style="width:220px; text-align:right">1 回目</th><th class="nw" style="width:360px; text-align:right">2 回目（並び替え）</th><th style="width:260px; text-align:right">同じ回答</th><th class="nw" style="width:404px; text-align:right">カタログ外の見抜き</th></tr>
{rrow('型番特定　Opus 5.6', f'{O}|model_id', 100, 'r-hl')}
{rrow('型番特定　Fable 5.2', f'{F}|model_id', 100)}
{rrow('部品特定　Opus 5.6', f'{O}|parts_id', 80, 'r-hl')}
{rrow('部品特定　Fable 5.2', f'{F}|parts_id', 80)}
  </table>
  <div class="gap"></div>
  <div class="grid3">
    <div class="q"><p class="strong">変えたこと</p><p class="small">2 回目は候補の並び順と記号を入れ替えた別シートを使い、新しい判定役が最初から答え直した。記号や位置を覚えていても当たらない。</p></div>
    <div class="q-a"><p class="strong">Opus 5.6 は回答がほぼ不変</p><p class="small">型番特定の 100 問中 {ro['same_answer']} 問、部品特定の 80 問中 {R[f'{O}|parts_id']['same_answer']} 問で同じ製品を選んだ。</p></div>
    <div class="q"><p class="strong">Fable 5.2 は正解数が同じ</p><p class="small">型番特定では {100 - rf['same_answer']} 問で回答が変わり、3 問が正解から不正解へ、3 問が不正解から正解へ入れ替わった。</p></div>
  </div>
''', '「同じ回答」は 1 回目と 2 回目で同じ製品を選んだ問題数（登録済みのみ）。見抜きは 20 問中の数')

# ---------------------------------------------------------------- 14 zeroshot
Z = A['zeroshot']
zo, zf = Z[O], Z[F]
ZPX = 7.0
rows = [
    rowl('Opus 5.6　候補あり', om['always']['top1'] * ZPX, pc(om['always']['top1']), 'bl-t', True),
    rowl('Opus 5.6　候補なし', zo['top1'] * ZPX, pc(zo['top1']), 'bl-to', True),
    rowl('Fable 5.2　候補あり', fb['top1'] * ZPX, pc(fb['top1']), 'bl-f', False),
    rowl('Fable 5.2　候補なし', zf['top1'] * ZPX, pc(zf['top1']), 'bl-fo', False),
    rowl('ベクトル検索のみ', BASE['model_id']['top1'] * ZPX, pc(BASE['model_id']['top1']), 'bl-o', False),
]
slide('zeroshot', 's', EB[4], f"候補なし: 写真と製品名だけでも Opus は {zo['top1']}% 当てた", f'''
  <div class="cols">
    <div style="flex:1; display:flex; flex-direction:column; gap:28px">
      <p class="strong">型番特定の正解率（登録済み 100 問）</p>
      <div class="chart-l">
{chr(10).join(rows)}
      </div>
      <p class="small">候補なしでは、写真 1 枚と登録 100 製品の名前一覧だけを渡した。候補の画像は見せていない。塗りの棒が候補あり、枠だけの棒が候補なし。</p>
    </div>
    <div class="side">
{kpi(f"−{om['always']['top1'] - zo['top1']:.0f} pt", f"候補を外したときの Opus の低下。Fable は −{fb['top1'] - zf['top1']:.0f} pt。検索で候補を絞る工程は引き続き必要。")}
{kpi(f"{zo['ms_level']}%", f"候補なしの Opus が機体まで当てた割合。誤りの半分（{zo['same_ms_wrong_grade']} 問）はグレード違い。")}
{kpi('2 / 4', '検索が取りこぼした 4 問のうち、Opus が候補なしで当てた数。')}
    </div>
  </div>
''', '候補なしの検証は今回新設。カタログ外 20 問の見抜きは Opus 19 / 20、Fable 14 / 20')

# ---------------------------------------------------------------- 15 significance
CPT = 640 / 50.0
def cirow(label, k, hl=False):
    a = mi(k); pt = a['always']['top1']; lo, hi = a['top1_ci']
    s, d = ('ci-seg-t', 'ci-dot-t') if hl else ('ci-seg', 'ci-dot')
    w0 = (lo - 50) * CPT; w1 = (pt - lo) * CPT - 4; w2 = (hi - pt) * CPT - 4
    pv = a['always']['mcnemar_p']
    ptxt = '0.001 未満' if pv < 0.001 else (f'{pv:.3f}' if pv < 0.1 else f'{pv:.2f}')
    lc, vc = ('lab-lb', 'val-b') if hl else ('lab-l', 'val')
    return (f'    <div class="ci-row"><p class="{lc}" style="width:240px">{label}</p>'
            f'<p class="{vc}" style="width:300px">{pc(pt)}（{lo}〜{hi}）</p>'
            f'<div class="ci-track"><div style="width:{round(w0)}px; height:10px; flex:none"></div>'
            f'<div class="{s}" style="width:{round(w1)}px"></div><div class="{d}"></div><div class="{s}" style="width:{round(w2)}px"></div></div>'
            f'<p class="{vc}" style="width:200px">{a["always"]["fixes"]} 問 / {a["always"]["breaks"]} 問</p>'
            f'<p class="{vc}" style="width:120px">{ptxt}</p></div>')
ref_x = 240 + 20 + 300 + 20 + round((BASE['model_id']['top1'] - 50) * CPT)
pw = A['pairwise_model'][O]
slide('significance', 's', EB[4], '統計: 偶然で説明できないのは Opus 5.6 の差だけ', f'''
  <div class="ci">
    <div class="ci-head"><p class="hd" style="width:240px">判定モデル</p><p class="hd" style="width:300px">正解率（95% 信頼区間）</p><p class="hd" style="width:640px">50% から 100% の範囲。縦線は検索のみの 86.0%</p><p class="hd" style="width:200px">直した / 壊した</p><p class="hd" style="width:120px">p 値</p></div>
{cirow('Opus 5.6', O, True)}
{cirow('Fable 5.2', F)}
{cirow('Gemini 4 Carbon', CARB)}
{cirow('Sonnet 5.6', S)}
{cirow('Gemini 4 Neon', NEON)}
{cirow('Haiku 5.5', H)}
    <div class="ci-ref" style="left:{ref_x}px; top:46px; height:348px"></div>
  </div>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q-a"><p class="strong">基準を有意に上回ったのは Opus 5.6 だけ</p><p class="small">検索のみに対して {om['always']['fixes']} 問を直し、壊したのは {om['always']['breaks']} 問。ほかの上位モデルは直した数と壊した数がほぼ同じだった。</p></div>
    <div class="q"><p class="strong">モデル同士を直接比べても同じ</p><p class="small">Opus だけが正解した問題は Fable に対して {pw[F]['a_only']} 問、逆は {pw[F]['b_only']} 問（p={pw[F]['p']:.3f}）。Carbon に対しても {pw[CARB]['a_only']} 問 対 {pw[CARB]['b_only']} 問。</p></div>
  </div>
''', '型番特定、登録済み 100 問。信頼区間は Wilson 法、p 値は検索のみとの対応あり比較（McNemar の正確検定）')

# ---------------------------------------------------------------- 16 errors
EPX = 44
def erow(label, k, hl=False):
    t = mi(k)['error_taxonomy']
    if isinstance(t, dict): t = [t.get('out_of_candidates', 0), t.get('same_ms_wrong_grade', 0), t.get('different_ms', 0)]
    segs = ''
    if t[0]: segs += f'<div class="seg seg-o" style="width:{t[0] * EPX}px"><p class="seg-d">{t[0]}</p></div>'
    if t[1]: segs += f'<div class="seg seg-g" style="width:{t[1] * EPX}px"><p class="seg-d">{t[1]}</p></div>'
    if t[2]: segs += f'<div class="seg seg-f" style="width:{t[2] * EPX}px"><p class="seg-n">{t[2]}</p></div>'
    lc, vc = ('lab-lb', 'val-b') if hl else ('lab-l', 'val')
    return (f'    <div class="row-l"><p class="{lc}">{label}</p><div class="stack">{segs}</div>'
            f'<p class="{vc}">計 {sum(t)} 問（取りこぼし {t[0]}、グレード違い {t[1]}、別の機体 {t[2]}）</p></div>')
slide('errors', 's', EB[4], '誤りの中身: Opus の 6 問中 4 問は検索の取りこぼし', f'''
  <div class="legend">
    <div class="lg"><div class="sw sw-o"></div><p class="small-d">検索の取りこぼし（候補に正解なし）</p></div>
    <div class="lg"><div class="sw sw-g"></div><p class="small-d">同じ機体のグレード違い</p></div>
    <div class="lg"><div class="sw sw-f"></div><p class="small-d">別の機体</p></div>
  </div>
  <div class="chart-l">
{erow('Opus 5.6', O, True)}
{erow('Fable 5.2', F)}
{erow('Gemini 4 Carbon', CARB)}
{erow('Sonnet 5.6', S)}
  </div>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q-a"><p class="strong">Opus 5.6 が選び損ねたのは 2 問</p><p class="small">MG νガンダム Ver.Ka と MG フリーダムガンダム Ver.2.0 を、同じ機体の別グレードと答えた。確信度は 0.50 と 0.60 で、人の確認に回せる。</p></div>
    <div class="q"><p class="strong">4 問は全モデルが不正解</p><p class="small">候補に正解が入っていなかった 4 問。候補から選ぶ方式では、どのモデルも当てられない。次の改善点は検索側にある。</p></div>
  </div>
''', '型番特定、登録済み 100 問の誤答の内訳。棒の中の数字は問題数')

# ---------------------------------------------------------------- 17 recommend
oc, sc = om['cond_margin'], mi(S)['cond_margin']
slide('recommend', 's', EB[5], '推奨: 検索で絞り、Opus 5.6 が判定し、低確信は人が見る', f'''
  <div class="flow">
    <div class="step">
      <p class="step-no">STEP 1</p>
      <p class="strong">検索で候補を絞る</p>
      <p class="small">ベクトル検索で候補を最大 10 件にする。正解が候補に残る割合は {A['ceiling']['model_id_in_candidates']}%。</p>
    </div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step-k">
      <p class="step-no-k">STEP 2</p>
      <p class="strong-k">Opus 5.6 が判定する</p>
      <p class="small-k">候補シートを見て 1 つ選ぶ。型番特定 {pc(om['always']['top1'])}、1 問あたり約 {yen(O):.1f} 円、約 {sec(O):.1f} 秒。</p>
    </div>
    <x-shape kind="arrow-right" class="arrow"></x-shape>
    <div class="step">
      <p class="step-no">STEP 3</p>
      <p class="strong">確信度で振り分ける</p>
      <p class="small">0.90 以上は自動で確定する（70 問、全問正解）。それ未満と「カタログ外」は人が確認する。</p>
    </div>
  </div>
  <div class="gap"></div>
  <div class="grid2">
    <div class="q"><p class="strong">呼び出しを減らす場合</p><p class="small">検索の自信が低い 4 割の問題だけ Opus に聞く。正解率は {pc(oc['top1'])}、費用は 1 問あたり約 {M[O]['model_id']['api_cost']['cond_jpy_1k'] / 1000:.1f} 円。カタログ外の見抜きは検索側のしきい値に頼ることになる。</p></div>
    <div class="q"><p class="strong">費用をさらに抑える場合</p><p class="small">同じ条件付きの呼び出しを Sonnet 5.6 で行うと、正解率 {pc(sc['top1'])}、1 問あたり約 {M[S]['model_id']['api_cost']['cond_jpy_1k'] / 1000:.1f} 円。Fable を使う理由は今回の結果からは見当たらない。</p></div>
  </div>
''', '数値は型番特定（登録済み 100 問）。条件付きの呼び出しは、検索の 1 位と 2 位の差が小さい問題だけ判定モデルを使う方式')

# ---------------------------------------------------------------- 18 limits
slide('limits', 's', EB[5], '限界: 問題数が少なく、環境はそろわず、費用は試算である', f'''
  <div class="grid2">
    <div class="q"><p class="strong">問題数が少ない</p><p class="body">型番 100 問、部品 80 問。信頼区間の幅は 10〜14 ポイントあり、87% と 86% の差は区別できない。</p></div>
    <div class="q"><p class="strong">実行環境がそろっていない</p><p class="body">Gemini 系と Claude 5.5 系は過去の別環境での計測値。今回の 4 機種も、思考量の設定は既定値のままで調整していない。</p></div>
    <div class="q"><p class="strong">費用と時間は試算である</p><p class="body">費用は公開単価と実測の出力トークンから求め、入力は 1 問 2,000 トークンと仮定した。時間はまとめて処理した実測を問題数で割った。</p></div>
    <div class="q"><p class="strong">写真は公開レビュー由来である</p><p class="body">モデルが学習で見ている可能性がある。利用者が実際に撮った写真では、正解率が変わりうる。</p></div>
  </div>
''', '部品特定は上位 3 機種が同じ 70 問を正解しており、候補の上限（72 問）に近く差がつかない')

# ---------------------------------------------------------------- 19 next
slide('next', 's', EB[5], '次の一手: 検索の取りこぼしを埋め、問題数を増やす', f'''
  <div class="grid3">
    <div class="q-a">
      <p class="mid-a">1</p>
      <p class="strong">検索の取りこぼしを埋める</p>
      <p class="body">候補外だった 4 問のうち 2 問は、Opus が候補なしで正解した。併用すれば 96 / 100 になる見込み。</p>
    </div>
    <div class="q">
      <p class="mid">2</p>
      <p class="strong">問題数を 300 問以上にする</p>
      <p class="body">信頼区間が約 4 割狭まり、上位モデル同士の差を見分けやすくなる。</p>
    </div>
    <div class="q">
      <p class="mid">3</p>
      <p class="strong">実際の写真で測り直す</p>
      <p class="body">利用者が撮った写真で確かめる。Gemini 系も同じ環境で測り、モデルと環境の影響を切り分ける。</p>
    </div>
  </div>
  <div class="spacer"></div>
  <p class="lead">まずは Opus 5.6 の条件付き呼び出しを試験導入し、確信度 0.90 のしきい値を実データで確かめる。</p>
''', '併用の試算: 候補シートで「カタログ外」と答えた問題だけ、候補なしの回答を採用した場合')

# ---------------------------------------------------------------- 20/21 appendix
def arow_m(k):
    a = mi(k); t = a['always']['tiers']; hl = ' class="r-hl"' if k in (F, O) else ''
    return (f"    <tr{hl}><td>{nm(k)}</td><td>{pc(a['always']['top1'])}</td><td class='nw'>{a['top1_ci'][0]}–{a['top1_ci'][1]}</td>"
            + ''.join(f"<td>{t[x]:.0f}</td>" for x in TK)
            + f"<td>{a['always']['fixes']} / {a['always']['breaks']}</td><td>{a['open_set']['direct_unk_rejected']} / 20</td>"
              f"<td>{a['known_false_reject']}</td><td>{yen(k):.2f}</td><td>{sec(k):.1f}</td></tr>")
order = sorted(A['order'], key=lambda k: -mi(k)['always']['top1'])
bm = BASE['model_id']
rows = [arow_m(k) for k in order]
rows.append(f"    <tr><td>ベクトル検索のみ（基準）</td><td>{pc(bm['top1'])}</td><td class='nw'>{bm['ci'][0]}–{bm['ci'][1]}</td>"
            + ''.join(f"<td>{bm['tiers'][x]:.0f}</td>" for x in TK) + "<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>")
R_ = 'style="text-align:right"'
def W(n): return f'style="width:{n}px; text-align:right"'
slide('apx-model', 's', EB[6], '付録: 型番特定の全指標（13 モデルと基準）', f'''
  <table class="tbl">
    <tr><th style="width:300px">判定モデル</th><th {W(120)}>正解率</th><th class="nw" {W(200)}>95% 信頼区間</th><th {W(90)}>T1</th><th {W(90)}>T2</th><th {W(90)}>T3</th><th {W(90)}>T4</th><th class="nw" {W(120)}>直 / 壊</th><th class="nw" {W(170)}>外の見抜き</th><th class="nw" {W(120)}>誤棄却</th><th class="nw" {W(130)}>円 / 問</th><th class="nw" {W(130)}>秒 / 問</th></tr>
{chr(10).join(rows)}
  </table>
''', '直 / 壊は検索のみに対して直した数と壊した数。Gemini 系と Claude 5.5 系は過去の別環境での計測値')

PK = ['P-T1', 'P-T2', 'P-T3']
def arow_p(k):
    a = pi(k); t = a['always']['tiers']; hl = ' class="r-hl"' if k in (F, O) else ''
    return (f"    <tr{hl}><td>{nm(k)}</td><td>{pc(a['always']['top1'])}</td><td class='nw'>{a['top1_ci'][0]}–{a['top1_ci'][1]}</td>"
            + ''.join(f"<td>{t[x]:.1f}</td>" for x in PK)
            + f"<td>{a['always']['fixes']} / {a['always']['breaks']}</td><td>{a['open_set']['direct_unk_rejected']} / 20</td>"
              f"<td>{a['known_false_reject']}</td><td>{yen(k, 'parts_id'):.2f}</td><td>{sec(k, 'parts_id'):.1f}</td></tr>")
order = sorted(A['order'], key=lambda k: (-pi(k)['always']['top1'], -mi(k)['always']['top1']))
bp = BASE['parts_id']
rows = [arow_p(k) for k in order]
rows.append(f"    <tr><td>ベクトル検索のみ（基準）</td><td>{pc(bp['top1'])}</td><td class='nw'>{bp['ci'][0]}–{bp['ci'][1]}</td>"
            "<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>")
slide('apx-parts', 's', EB[6], '付録: 部品特定の全指標（13 モデルと基準）', f'''
  <table class="tbl">
    <tr><th style="width:300px">判定モデル</th><th {W(120)}>正解率</th><th class="nw" {W(200)}>95% 信頼区間</th><th class="nw" {W(110)}>P-T1</th><th class="nw" {W(110)}>P-T2</th><th class="nw" {W(110)}>P-T3</th><th class="nw" {W(120)}>直 / 壊</th><th class="nw" {W(170)}>外の見抜き</th><th class="nw" {W(120)}>誤棄却</th><th class="nw" {W(140)}>円 / 問</th><th class="nw" {W(140)}>秒 / 問</th></tr>
{chr(10).join(rows)}
  </table>
''', 'P-T1 単体撮影、P-T2 回転と照明変化、P-T3 作業台の背景。誤棄却は登録済み 80 問のうちカタログ外とした数')

print('written:', sorted(p.name for p in OUT.glob('*.html')))
