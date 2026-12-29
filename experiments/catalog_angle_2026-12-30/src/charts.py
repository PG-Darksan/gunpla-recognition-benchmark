"""頁に入れる図（SVG と表）。値は out/angle.pkl と out/count.pkl から読む"""
import math, html
BLUE, ORANGE, INK, INK2, MUTED, GRID, SURF = "#257de0", "#f47230", "#14171a", "#374151", "#5b6673", "#e2dfd7", "#faf9f6"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
def lines(cid, title, panels, X, ylab="正解率（%）"):
    """panels=[(見出し, {系列名:(色,[値])})]。小さな図を並べ、縦軸は共通"""
    W, H, L, R, T, B = 420, 270, 36, 52, 14, 44; n = len(X); x = lambda i: L + (W - L - R) * i / (n - 1); y = lambda v: T + (H - T - B) * (1 - v / 100); out = []
    for pi, (h, S) in enumerate(panels):
        g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(h)}の折れ線。値は下の表に有る" data-x="{html.escape("|".join(X))}" data-s="{html.escape("|".join(k + ":" + c + ":" + ",".join(f"{v:.1f}" for v in vs) for k, (c, vs) in S.items()))}" data-g="{L},{W - R},{T},{H - B}">', f'<text x="{L}" y="18" font-size="15" font-weight="700" fill="{INK}">{html.escape(h)}</text>']
        for v in (0, 25, 50, 75, 100): g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/><text x="{L - 8}" y="{y(v) + 4.5:.1f}" font-size="13" text-anchor="end" fill="{MUTED}">{v}</text>')
        for i, t in enumerate(X): g.append(f'<text x="{x(i):.1f}" y="{H - B + 20}" font-size="13" text-anchor="middle" fill="{MUTED}">{t}</text>')
        g.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" font-size="13" text-anchor="middle" fill="{MUTED}">カタログ写真の枚数（1製品あたり）</text>'); ends = sorted(((vs[-1], k, c) for k, (c, vs) in S.items()), reverse=True); ys = []
        for k, (c, vs) in S.items():
            g.append(f'<polyline points="{" ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vs))}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'); g += [f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="{c}" stroke="{SURF}" stroke-width="2"/>' for i, v in enumerate(vs)]
        for v, k, c in ends:
            p = y(v) + 4.5
            if ys and p - ys[-1] < 17: p = ys[-1] + 17
            ys.append(p); g.append(f'<text x="{x(n - 1) + 10:.1f}" y="{p:.1f}" font-size="14" font-weight="700" fill="{INK}">{v:.0f}%</text>')
        g.append('<line class="cross" y1="%d" y2="%d" stroke="%s" visibility="hidden"/></svg>' % (T, H - B, MUTED)); out.append("<figure>" + "".join(g) + "</figure>")
    leg = "".join(f'<span><i style="background:{c}"></i>{html.escape(k)}</span>' for k, (c, _) in panels[0][1].items())
    return f'<div class="chart" id="{cid}"><p class="ct">{html.escape(title)}</p><div class="leg">{leg}</div><div class="panels">{"".join(out)}</div><div class="tip" hidden></div></div>'
def heat(M, rows, cols, corner):
    t = f'<table class="heat"><thead><tr><th scope="col">{corner}</th>' + "".join(f'<th scope="col">{c}</th>' for c in cols) + "</tr></thead><tbody>"
    for r, row in zip(rows, M):
        t += f'<tr><th scope="row">{r}</th>'
        for v in row: i = min(12, max(0, int(v / 100 * 13))); t += f'<td style="background:{RAMP[i]};color:{"#fff" if i >= 7 else INK}">{v:.0f}%</td>'
        t += "</tr>"
    return t + "</tbody></table>"
def compass(order, sub):
    """上から見た図。人形は下向き（手前が正面）。order={向き:番号}、sub={向き:説明}"""
    P = dict(f=(0, "正面"), d=(45, "斜め前"), s=(90, "横"), r=(135, "斜め後ろ"), b=(180, "背面")); g = ['<svg viewBox="0 0 520 380" role="img" aria-label="上から見た、写真を撮る位置の図">', f'<circle cx="230" cy="190" r="128" fill="none" stroke="{GRID}" stroke-width="1.5"/>', f'<rect x="196" y="176" width="68" height="28" rx="12" fill="#cdc9be"/><circle cx="230" cy="190" r="13" fill="{MUTED}"/><path d="M230 236 l-9 -16 h18 z" fill="{MUTED}"/>', f'<text x="230" y="160" font-size="13" text-anchor="middle" fill="{MUTED}">上から見た図</text>', f'<text x="230" y="256" font-size="13" text-anchor="middle" fill="{MUTED}">胸の向き</text>']
    for a, (deg, nm) in P.items():
        t = math.radians(deg); cx, cy = 230 + 128 * math.sin(t), 190 + 128 * math.cos(t); on = a in order
        g.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{17 if on else 9}" fill="{BLUE if on else SURF}" stroke="{SURF if on else MUTED}" stroke-width="2"/>' + (f'<text x="{cx:.1f}" y="{cy + 6:.1f}" font-size="17" font-weight="700" text-anchor="middle" fill="#fff">{order[a]}</text>' if on else ""))
        tx, ty, an = (cx + 26, cy + 1, "start") if 0 < deg < 180 else (cx + 26, cy + (10 if deg == 0 else -4), "start")
        g.append(f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="16" font-weight="700" text-anchor="{an}" fill="{INK}">{nm}</text><text x="{tx:.1f}" y="{ty + 18:.1f}" font-size="13" text-anchor="{an}" fill="{INK2}">{sub.get(a, "")}</text>')
    return "".join(g) + "</svg>"
CSS = """
    .chart { position: relative; margin: 18px 0 8px; }
    .ct { font-weight: 700; color: var(--ink); margin-bottom: 4px; }
    .leg { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: .88rem; color: var(--ink-2); }
    .leg i { display: inline-block; width: 18px; height: 3px; border-radius: 2px; margin-right: 7px; vertical-align: middle; }
    .panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px 20px; }
    .panels figure { margin: 8px 0 0; max-width: 600px; } .panels svg, .compass svg { display: block; width: 100%; height: auto; font-family: inherit; }
    .compass { max-width: 520px; margin: 14px 0; }
    .tip { position: absolute; pointer-events: none; background: #fff; border: 1px solid var(--strong); border-radius: 6px; padding: 7px 10px; font-size: .84rem; line-height: 1.5; box-shadow: 0 2px 8px rgba(0,0,0,.09); white-space: nowrap; z-index: 2; }
    .tip b { margin-right: 6px; } .tip i { display: inline-block; width: 12px; height: 3px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
    th small { display: block; font-weight: 400; } .tight td, .tight th { white-space: normal; word-break: normal; } @media (max-width: 480px) { .heat th, .heat td { font-size: .82rem !important; } }
    .heat { border-collapse: separate; border-spacing: 2px; table-layout: fixed; }
    .heat th, .heat td { border: 0; padding: 10px 4px; text-align: center; white-space: normal; font-size: .92rem; } .heat tbody th { text-align: left; font-weight: 600; padding-left: 0; } .heat td { border-radius: 4px; }
"""
JS = """
  document.querySelectorAll('.chart').forEach(function (c) {
    var tip = c.querySelector('.tip');
    c.querySelectorAll('svg').forEach(function (s) {
      var X = s.dataset.x.split('|'), S = s.dataset.s.split('|').map(function (t) { var p = t.split(':'); return { n: p[0], c: p[1], v: p[2].split(',') }; }), g = s.dataset.g.split(',').map(Number), cr = s.querySelector('.cross'), cur = X.length - 1;
      function show(i) {
        cur = i; var r = s.getBoundingClientRect(), b = c.getBoundingClientRect(), k = r.width / s.viewBox.baseVal.width, x = g[0] + (g[1] - g[0]) * i / (X.length - 1);
        cr.setAttribute('x1', x); cr.setAttribute('x2', x); cr.setAttribute('visibility', 'visible'); tip.textContent = ''; var h = document.createElement('div'); h.textContent = X[i] + '枚'; tip.appendChild(h);
        S.forEach(function (q) { var d = document.createElement('div'), m = document.createElement('i'), v = document.createElement('b'); m.style.background = q.c; v.textContent = q.v[i] + '%'; d.appendChild(m); d.appendChild(v); d.appendChild(document.createTextNode(q.n)); tip.appendChild(d); });
        tip.hidden = false; var l = r.left - b.left + x * k + 12; if (l + tip.offsetWidth > b.width) l = r.left - b.left + x * k - tip.offsetWidth - 12; tip.style.left = Math.max(0, l) + 'px'; tip.style.top = (r.top - b.top + g[3] * k - tip.offsetHeight - 8) + 'px';
      }
      function hide() { tip.hidden = true; cr.setAttribute('visibility', 'hidden'); }
      s.setAttribute('tabindex', '0'); s.addEventListener('pointermove', function (e) { var r = s.getBoundingClientRect(), k = r.width / s.viewBox.baseVal.width; show(Math.max(0, Math.min(X.length - 1, Math.round(((e.clientX - r.left) / k - g[0]) / (g[1] - g[0]) * (X.length - 1))))); });
      s.addEventListener('pointerleave', hide); s.addEventListener('blur', hide); s.addEventListener('focus', function () { show(cur); }); s.addEventListener('keydown', function (e) { if (e.key === 'ArrowRight') { show(Math.min(X.length - 1, cur + 1)); e.preventDefault(); } if (e.key === 'ArrowLeft') { show(Math.max(0, cur - 1)); e.preventDefault(); } });
    });
  });
"""
