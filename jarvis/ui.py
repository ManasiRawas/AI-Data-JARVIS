"""How JARVIS looks: the dataset core, the page styles and the chart style."""
from __future__ import annotations

import html
import json
import math

import pandas as pd
import plotly.graph_objects as go

INK, PANEL, LINE, TEXT, MUTED = "#06191f", "#0b242c", "#1b4550", "#e6f0ee", "#93b3b8"
AMBER, TEAL, CORAL, QUIET, BAR = "#ffb454", "#2aa79b", "#ef7d6b", "#40707b", "#c9822a"

CSS = f"""
<style>
.block-container{{padding-top:3.4rem;max-width:1220px}}
[data-testid=stHeader]{{background:transparent}}
.mark{{font-family:'Chakra Petch',sans-serif;font-weight:600;font-size:1.7rem;letter-spacing:.14em;color:{TEXT};line-height:1.1}}
.mark{{padding-bottom:6px}}[data-testid=stButtonGroup] button{{padding:.5rem 1.15rem;font-size:1rem}}
.mark small{{display:block;font:400 .86rem 'IBM Plex Sans',sans-serif;letter-spacing:0;color:{MUTED};margin-top:2px}}
.say{{font-size:1.16rem;line-height:1.6;max-width:62ch}} .say b{{color:{AMBER};font-weight:600}}
.find{{border-top:1px solid {LINE};padding:20px 0 14px;display:grid;grid-template-columns:2.2rem minmax(0,1.15fr) minmax(0,1fr);gap:6px 22px}}
.find .no{{font-family:'Chakra Petch',sans-serif;font-size:1.5rem;color:{AMBER};line-height:1.2}}
.find h4{{margin:0;padding:0;font:500 1.14rem/1.4 'IBM Plex Sans',sans-serif;color:{TEXT}}} .find p{{margin:.45rem 0 0;color:{MUTED};font-size:.93rem;line-height:1.5}}
.bars{{width:100%;border-collapse:collapse;font-size:.86rem}} .bars td{{padding:3px 6px;border:0;color:{MUTED};vertical-align:middle}}
.bars td:first-child{{white-space:nowrap;max-width:150px;overflow:hidden;text-overflow:ellipsis}} .bars td.t{{width:55%}} .bars td.v{{text-align:right;font-family:'IBM Plex Mono',monospace;color:{TEXT};white-space:nowrap}}
.bars i{{display:block;height:10px;border-radius:0 3px 3px 0;background:{QUIET}}} .bars tr.hot i{{background:{BAR}}} .bars tr.hot td:first-child{{color:{TEXT}}}
.note{{color:{MUTED};font-size:.93rem;line-height:1.55;max-width:75ch}}
.tag{{display:inline-block;border:1px solid {LINE};border-radius:3px;padding:1px 8px;font-size:.8rem;color:{MUTED}}}
.src{{border-left:2px solid {AMBER};padding:4px 12px;margin:8px 0;font-size:.9rem;color:{MUTED}}} .src b{{color:{TEXT}}}
.big{{font-family:'Chakra Petch',sans-serif;font-size:3rem;line-height:1;color:{AMBER}}}
@media(max-width:720px){{.find{{grid-template-columns:1.6rem minmax(0,1fr)}}.find .viz{{grid-column:1/-1}}.say{{font-size:1.05rem}}}}
</style>"""


def pretty(t: str) -> str:
    return str(t).replace("_", " ")


def safe(t: str) -> str:
    """Text that is about to pass through Markdown: no accidental LaTeX."""
    return str(t).replace("$", "\\$")


def core(status: list[dict], speech: str, name: str) -> str:
    """
    The dataset, drawn. One arc per column: its length is how much of the column is
    filled in, its colour is whether it can be used. Speaking makes the centre move.
    """
    cols = status[:72]
    n = max(len(cols), 1)
    step = 360 / n
    gap = min(3.0, step * 0.25)

    def arc(a0, a1, r):
        x0, y0 = 200 + r * math.sin(math.radians(a0)), 200 - r * math.cos(math.radians(a0))
        x1, y1 = 200 + r * math.sin(math.radians(a1)), 200 - r * math.cos(math.radians(a1))
        return f"M{x0:.2f} {y0:.2f}A{r} {r} 0 {int(a1 - a0 > 180)} 1 {x1:.2f} {y1:.2f}"

    arcs = []
    for i, c in enumerate(cols):
        a0, a1 = i * step + gap / 2, (i + 1) * step - gap / 2
        state = "ready from the start" if c["ready_before"] else "fixed" if c["ready"] else "needs your decision"
        colour = TEAL if c["ready_before"] else AMBER if c["ready"] else CORAL
        a2 = a0 + max((a1 - a0) * c["filled"], 0.6)
        tip = html.escape(json.dumps([pretty(c["column"]), f"{c['filled']:.0%} filled", state]), quote=True)
        arcs.append(f'<g class="a" tabindex="0" role="img" aria-label="{html.escape(str(c["column"]))}: {c["filled"]:.0%} filled, {state}" data-t="{tip}" style="--d:{i * 0.03:.2f}s">'
                    f'<path d="{arc(a0, a1, 168)}" stroke="{LINE}" stroke-width="20"/><path class="f" pathLength="1" d="{arc(a0, a2, 168)}" stroke="{colour}" stroke-width="20"/></g>')
    ticks = "".join(f'<path d="{arc(k * 6, k * 6 + (2.4 if k % 5 else 4.6), 138)}" stroke="{QUIET if k % 5 else MUTED}" stroke-width="{4 if k % 5 else 8}"/>' for k in range(60))
    ready, total = sum(c["ready"] for c in status), len(status)
    counts = [(TEAL, "ready from the start", sum(c["ready_before"] for c in status)), (AMBER, "fixed by JARVIS", sum(c["ready"] and not c["ready_before"] for c in status)),
              (CORAL, "needs your decision", sum(not c["ready"] for c in status))]
    legend = "".join(f'<span><i style="background:{k}"></i>{v} {t}</span>' for k, t, v in counts if v)
    return f"""<!doctype html><meta charset=utf-8><link rel=stylesheet href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600&family=IBM+Plex+Sans:wght@400;500&display=swap">
<style>
*{{box-sizing:border-box}}body{{margin:0;font-family:'IBM Plex Sans',system-ui,sans-serif;color:{TEXT};text-align:center;overflow:hidden}}
svg{{width:min(100%,330px);display:block;margin:auto}}path{{fill:none}}
.a{{cursor:pointer;outline:none}}.a:hover path,.a:focus path{{stroke-width:27}}.a .f{{stroke-dasharray:1;animation:draw .7s var(--d) both ease-out}}
@keyframes draw{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
#ticks{{transform-origin:200px 200px;animation:turn 90s linear infinite}}@keyframes turn{{to{{transform:rotate(360deg)}}}}
#pulse{{transform-origin:200px 200px;opacity:.5}}.on #pulse{{animation:beat .62s ease-in-out infinite alternate}}.on #ticks{{animation-duration:14s}}
@keyframes beat{{from{{transform:scale(.93);opacity:.4}}to{{transform:scale(1.07);opacity:1}}}}
#n{{font:600 62px 'Chakra Petch',sans-serif;fill:{TEXT}}}#l,#m{{font:400 17px 'IBM Plex Sans',sans-serif;fill:{MUTED}}}
.lg{{display:flex;flex-wrap:wrap;gap:2px 14px;justify-content:center;font-size:12.5px;color:{MUTED};margin:6px 0 12px}}.lg i{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}}
button{{font:500 15px 'IBM Plex Sans',sans-serif;color:{INK};background:{AMBER};border:0;border-radius:4px;padding:10px 18px;cursor:pointer}}button:hover{{background:#ffc67d}}button:focus-visible{{outline:2px solid {TEXT};outline-offset:2px}}
@media(prefers-reduced-motion:reduce){{*,#ticks,#pulse{{animation:none!important}}}}
</style>
<div id=w><svg viewBox="0 0 400 400" aria-label="{html.escape(name)}: {ready} of {total} columns ready">{''.join(arcs)}<g id=ticks>{ticks}</g>
<circle id=pulse cx=200 cy=200 r=112 fill=none stroke="{AMBER}" stroke-width=2 />
<text id=n x=200 y=212 text-anchor=middle>{ready}/{total}</text><text id=l x=200 y=240 text-anchor=middle>columns ready</text><text id=m x=200 y=262 text-anchor=middle></text></svg>
<div class=lg>{legend}</div><button id=b>Read me the briefing</button></div>
<script>
const $=i=>document.getElementById(i),N={json.dumps(f"{ready}/{total}")},say={json.dumps(speech).replace("</", "<" + chr(92) + "/")};
const fit=(t)=>{{$('n').textContent=t;$('n').style.fontSize=Math.max(20,Math.min(62,380/t.length))+'px'}};
document.querySelectorAll('.a').forEach(g=>{{const t=JSON.parse(g.dataset.t);
 const on=()=>{{fit(t[0]);$('l').textContent=t[1];$('m').textContent=t[2]}},off=()=>{{fit(N);$('l').textContent='columns ready';$('m').textContent=''}};
 g.onmouseenter=on;g.onfocus=on;g.onmouseleave=off;g.onblur=off}});
const b=$('b'),S=window.speechSynthesis;let going=false;
const stop=()=>{{going=false;$('w').classList.remove('on');b.textContent='Read me the briefing'}};
if(!S)b.style.display='none';else{{S.getVoices();
b.onclick=()=>{{if(going){{S.cancel();stop();return}}
 S.cancel();const v=S.getVoices(),pick=v.find(x=>/en-GB/.test(x.lang)&&/male|daniel|george|arthur/i.test(x.name)&&!/female/i.test(x.name))||v.find(x=>/en-GB/.test(x.lang))||v.find(x=>/^en/.test(x.lang));
 const parts=say.match(/[^.!?]+[.!?]+(\\s|$)|[^.!?]+$/g)||[say];going=true;$('w').classList.add('on');b.textContent='Stop';
 parts.forEach((p,i)=>{{const u=new SpeechSynthesisUtterance(p);if(pick)u.voice=pick;u.lang=pick?pick.lang:'en-GB';u.rate=1.02;u.pitch=.92;if(i==parts.length-1)u.onend=stop;u.onerror=e=>{{if(e.error!='canceled'&&e.error!='interrupted')stop()}};S.speak(u)}})}};
addEventListener('pagehide',()=>S.cancel())}}
</script>"""


def bars(table: pd.DataFrame, show, hot: str | None = None, limit: int = 6) -> str:
    """Small HTML bar table: group, bar, value. The group being talked about is lit."""
    t = table
    if len(t) > limit:
        big = t[t["rows"] >= max(30, 0.01 * t["rows"].sum())]
        t = big if len(big) >= 3 else t
        if len(t) > limit:
            t = pd.concat([t.head(limit // 2), t.tail(limit - limit // 2)])
    top = max(float(t["value"].abs().max()), 1e-9)
    hot = hot if hot in set(t["group"]) else str(t.loc[t["value"].idxmax(), "group"])
    rows = "".join(f'<tr class="{"hot" if str(r.group) == hot else ""}" title="{r.rows:,.0f} rows"><td>{html.escape(str(r.group))}</td><td class=t><i style="width:{max(abs(r.value) / top * 100, 1):.0f}%"></i></td>'
                   f'<td class=v>{html.escape(show(r.value))}</td></tr>' for r in t.itertuples())
    return f'<table class="bars">{rows}</table>'


def finding(no: int, f, show, hot: str | None = None) -> str:
    viz = bars(f.table, show, hot) if len(f.table) and "group" in f.table else spark(f.table, show) if "month" in f.table else ""
    return (f'<div class="find"><div class="no">{no}</div><div><h4>{html.escape(pretty(f.title))}</h4><p>{html.escape(pretty(f.detail))}</p>'
            f'<p><span class="tag" title="{html.escape(f.test)}">{f.level} effect</span></p></div><div class="viz">{viz}</div></div>')


def spark(t: pd.DataFrame, show) -> str:
    v = t["value"].tolist()
    if len(v) < 2:
        return ""
    lo, hi = min(v + [0]), max(v)
    pt = [(8 + i * 344 / (len(v) - 1), 92 - (x - lo) / ((hi - lo) or 1) * 78) for i, x in enumerate(v)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pt)
    return (f'<svg viewBox="0 0 360 118" style="width:100%" role="img" aria-label="Monthly values"><polyline points="{line}" fill="none" stroke="{QUIET}" stroke-width="2"/>'
            f'<circle cx="{pt[-1][0]:.1f}" cy="{pt[-1][1]:.1f}" r="5" fill="{AMBER}"/><text x="{pt[-1][0] - 10:.0f}" y="{pt[-1][1] + 4:.0f}" text-anchor="end" fill="{TEXT}" font-size="14">{html.escape(show(v[-1]))}</text>'
            f'<text x="8" y="112" fill="{MUTED}" font-size="12">{t["month"].iloc[0]:%b %Y}</text><text x="352" y="112" text-anchor="end" fill="{MUTED}" font-size="12">{t["month"].iloc[-1]:%b %Y}</text></svg>')


def style(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=8, r=16, t=46 if title else 12, b=8),
                      font=dict(family="IBM Plex Sans, sans-serif", color=MUTED, size=13), title=dict(text=title, font=dict(size=16, color=TEXT)) if title else None,
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(color=TEXT)), colorway=[BAR, TEAL, "#6f8fe8"], bargap=0.28)
    fig.update_xaxes(gridcolor="#12323b", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#12323b", zeroline=False, linecolor=LINE)
    return fig


def bar_chart(x, y, text, hover, highlight=None, height: int = 340, title: str | None = None, percent: bool = False, reference: float | None = None) -> go.Figure:
    x = [str(v) for v in x]
    flip = len(x) > 7 or max((len(v) for v in x), default=0) > 14
    colors = [BAR if highlight is None or v == highlight else QUIET for v in x]
    kw = dict(marker_color=colors, text=text, textposition="outside", cliponaxis=False, customdata=hover, textfont=dict(color=TEXT))
    if flip:
        fig = go.Figure(go.Bar(x=list(y), y=x, orientation="h", hovertemplate="%{y}<br>%{customdata}<extra></extra>", **kw))
        fig.update_yaxes(autorange="reversed", type="category")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(showgrid=False)
        height = max(height, 30 * len(x) + 60)
    else:
        fig = go.Figure(go.Bar(x=x, y=list(y), hovertemplate="%{x}<br>%{customdata}<extra></extra>", **kw))
        fig.update_xaxes(type="category")
        fig.update_yaxes(visible=False)
    fig = style(fig, height, title)
    if flip:
        fig.update_layout(margin_r=70)
        fig.update_yaxes(showgrid=False)
    if reference is not None:
        (fig.add_vline if flip else fig.add_hline)(reference, line=dict(color=MUTED, dash="dot", width=1), annotation_text="overall", annotation_font_color=TEXT, annotation_bgcolor=INK)
    return fig
