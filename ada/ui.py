"""How ADA looks: the dataset core, the page styles and the chart style."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

INK, PANEL, LINE, TEXT, MUTED = "#000308", "#000d20", "#0d58c3", "#effcff", "#a5d4f5"
ACCENT, GOOD, WORSE, QUIET, BAR = "#59dfff", "#59dfff", "#ff7a66", "#0b4a9e", "#14a0ff"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Silkscreen:wght@400;700&display=swap');
.block-container{{padding-top:2.6rem;max-width:1400px}}.stApp{{background:{INK}}}
.st-key-sky{{position:fixed!important;inset:0;z-index:0;pointer-events:none;width:100vw!important;height:100vh!important}}.st-key-sky *{{height:100%!important;width:100%!important;pointer-events:none}}
[data-testid=stMainBlockContainer]>[data-testid=stVerticalBlock]>*:not(.st-key-sky):not(:has(.st-key-sky)){{position:relative;z-index:1}}
[data-testid=stBottom]{{background:transparent!important;z-index:5}}[data-testid=stBottom]>div,[data-testid=stBottomBlockContainer]{{background:transparent!important}}[data-testid=stBottomBlockContainer]{{padding-bottom:1.3rem;max-width:900px;margin:auto}}
[data-testid=stMainBlockContainer]>[data-testid=stVerticalBlock]>*:has(>.st-key-bar),[data-testid=stMainBlockContainer]>[data-testid=stVerticalBlock]>.st-key-bar{{position:fixed!important;bottom:1.3rem;left:50%;transform:translateX(-50%);width:min(740px,92vw)!important;z-index:6!important}}[data-testid=stMainBlockContainer]{{padding-bottom:8rem}}
[data-testid=stChatInput]>div{{background:#020a1a!important;border:1px solid {BAR}!important;border-radius:14px;box-shadow:0 0 26px #14a0ff66;transition:box-shadow .25s}}[data-testid=stChatInput]:focus-within>div{{box-shadow:0 0 44px #14a0ffb0}}
[data-testid=stButtonGroup] button,.stButton button,.stDownloadButton button,[data-testid=stPopover] button{{background:#000d22e6!important;border:1px solid {LINE}!important;transition:box-shadow .2s,border-color .2s,transform .2s}}
[data-testid=stButtonGroup] button:hover,.stButton button:hover,.stDownloadButton button:hover,[data-testid=stPopover] button:hover{{border-color:{BAR}!important;box-shadow:0 0 20px #14a0ff80;color:#fff!important}}.stButton button:active{{transform:scale(.97)}}
[data-testid=stSelectbox] [role=group],[data-testid=stExpander] details,[data-testid=stVerticalBlockBorderWrapper],[data-testid=stChatMessage]{{background:#000b1ce0!important}}[data-testid=stSelectbox] [role=group]:hover{{box-shadow:0 0 16px #14a0ff66}}
[data-testid=stMetric]{{background:#000b1ce0;border:1px solid {LINE};border-radius:10px;padding:14px 18px}}[data-testid=stMetricValue]{{font-family:'Chakra Petch',sans-serif;text-shadow:0 0 22px #14a0ff}}
[class*=st-key-find_]{{background:#000814d9;border:1px solid {LINE};border-radius:6px;padding:34px 22px 16px;position:relative;transition:box-shadow .25s,border-color .25s}}[class*=st-key-find_]:hover{{border-color:{BAR};box-shadow:0 0 34px #14a0ff55}}[class*=st-key-find_] .find{{border-top:0}}
[class*=st-key-find_]::before,.st-key-term::before{{content:"> finding";position:absolute;top:0;left:0;right:0;height:27px;padding:0 12px;border-bottom:1px solid {LINE};background:linear-gradient(90deg,#04306e,#000d20 70%);font:500 .8rem/26px 'IBM Plex Mono',monospace;color:{ACCENT};border-radius:5px 5px 0 0}}
[class*=st-key-find_]::after,.st-key-term::after{{content:"0101";position:absolute;top:0;right:12px;font:500 .8rem/26px 'IBM Plex Mono',monospace;color:{ACCENT}}}.st-key-find_inside::before{{content:"> rows behind the bar"}}.st-key-term::before{{content:"> ada: briefing"}}
.st-key-term{{position:relative;background:#000814d9;border:1px solid {BAR};border-radius:6px;padding:44px 24px 22px;box-shadow:0 0 40px #14a0ff55}}
.st-key-term .say{{font-family:'IBM Plex Mono',monospace;font-size:1.06rem;padding-left:1.5em;text-indent:-1.5em;margin:0 0 .7rem}}.st-key-term .say::before{{content:"> ";color:{BAR}}}.st-key-term .say b{{text-shadow:0 0 14px {BAR}}}.st-key-term .say:last-child::after{{content:"_";color:{ACCENT};animation:blink 1s steps(1) infinite}}@keyframes blink{{50%{{opacity:0}}}}
[data-testid=stPlotlyChart]{{background:#000814d9;border:1px solid {LINE};border-radius:6px;padding:10px}}[data-testid=stButtonGroup] button,.stButton button,.stDownloadButton button{{font-family:'IBM Plex Mono',monospace}}
.note,.say,[data-testid=stCaptionContainer],label,h1,h2,h3{{text-shadow:0 0 6px #000308,0 0 12px #000308,0 1px 3px #000308}}
.note{{background:#000814d0;border-radius:4px;padding:6px 10px;width:fit-content}}[data-testid=stExpander] .note,.st-key-term .note{{background:none;padding:0}}[data-testid=stColumn] .say:not(.st-key-term *){{background:#000814d0;border-radius:4px;padding:8px 12px;width:fit-content}}[data-testid=stCaptionContainer]{{background:#000814b8;border-radius:4px;padding:2px 8px;width:fit-content}}
.ring{{width:168px;height:168px;border-radius:50%;display:grid;place-items:center;background:conic-gradient({BAR} calc(var(--p)*1%),#04264f 0);box-shadow:0 0 40px #14a0ff70}}.ring b{{width:134px;height:134px;border-radius:50%;background:{INK};display:grid;place-items:center;font:600 2.4rem 'Chakra Petch',sans-serif;color:#fff}}
@keyframes grow{{from{{width:0}}}}@media(prefers-reduced-motion:no-preference){{.bars i{{animation:grow .7s cubic-bezier(.2,.8,.2,1)}}}}
[data-testid=stHeader]{{background:transparent}}
.mark{{font-family:'Silkscreen','Chakra Petch',monospace;font-weight:700;font-size:3rem;letter-spacing:.04em;color:{ACCENT};line-height:1.1;text-shadow:0 0 10px {BAR},0 0 34px {BAR}}}
.mark{{padding-bottom:6px}}[data-testid=stButtonGroup] button{{padding:.5rem 1.15rem;font-size:1rem}}
.mark small{{display:block;font:400 .86rem 'IBM Plex Sans',sans-serif;letter-spacing:0;color:{MUTED};margin-top:2px}}
.say{{font-size:1.24rem;line-height:1.6;max-width:62ch}} .say b{{color:{ACCENT};font-weight:600}}
.find{{border-top:1px solid {LINE};padding:20px 0 14px;display:grid;grid-template-columns:2.2rem minmax(0,1.15fr) minmax(0,1fr);gap:6px 22px}}
.find .no{{font-family:'Chakra Petch',sans-serif;font-size:1.5rem;color:{ACCENT};line-height:1.2}}
.find h4{{margin:0;padding:0;font:500 1.14rem/1.4 'IBM Plex Sans',sans-serif;color:{TEXT}}} .find p{{margin:.45rem 0 0;color:{MUTED};font-size:.93rem;line-height:1.5}}
.bars{{width:100%;border-collapse:collapse;font-size:.86rem}} .bars td{{padding:3px 6px;border:0;color:{MUTED};vertical-align:middle}}
.bars td:first-child{{white-space:nowrap;max-width:150px;overflow:hidden;text-overflow:ellipsis}} .bars td.t{{width:55%}} .bars td.v{{text-align:right;font-family:'IBM Plex Mono',monospace;color:{TEXT};white-space:nowrap}}
.bars i{{display:block;height:10px;border-radius:0 3px 3px 0;background:{QUIET}}} .bars tr.hot i{{background:{BAR};box-shadow:0 0 12px {BAR}}} .bars tr.hot td:first-child{{color:{TEXT}}}
.note{{color:{MUTED};font-size:.93rem;line-height:1.55;max-width:75ch}}
.tag{{display:inline-block;border:1px solid {LINE};border-radius:3px;padding:1px 8px;font-size:.8rem;color:{MUTED}}}
.src{{border-left:2px solid {ACCENT};padding:4px 12px;margin:8px 0;font-size:.9rem;color:{MUTED}}} .src b{{color:{TEXT}}}
.big{{font-family:'Chakra Petch',sans-serif;font-size:3rem;line-height:1;color:{ACCENT}}}
@media(max-width:720px){{.find{{grid-template-columns:1.6rem minmax(0,1fr)}}.find .viz{{grid-column:1/-1}}.say{{font-size:1.05rem}}}}
[data-testid=stButtonGroup] button[aria-checked=true] *{{color:#fff!important}}[data-testid=stButtonGroup] button[aria-checked=true]{{background:linear-gradient(#0b81fc,#0757c4)!important;border-color:{ACCENT}!important;box-shadow:0 0 24px #14a0ffa0}}
</style>"""


def pretty(t: str) -> str:
    return str(t).replace("_", " ")


def safe(t: str) -> str:
    """Text that is about to pass through Markdown: no accidental LaTeX."""
    return str(t).replace("$", "\\$")


_core = components.declare_component("ada_core", path=str(Path(__file__).parent / "core"))

_sky = components.declare_component("ada_sky", path=str(Path(__file__).parent / "sky"))


def sky():
    """White sparkles behind the whole page."""
    with st.container(key="sky"):
        _sky(key="sky_canvas", default=None)


def core(status: list[dict], speech: str = "", side: bool = False, say: str = "", say_id: str = "", size: int = 430, key: str = "core"):
    """
    ADA's core: one arc per column (its length is how much is filled in, its shade is whether it can be used)
    around a ball of rows. Click a column to study it, or talk to it. Returns what the person did, or None.
    """
    cols = [{"column": c["column"], "name": pretty(c["column"]), "filled": round(float(c["filled"]), 3),
             "state": "ready" if c["ready_before"] else "fixed" if c["ready"] else "open",
             "note": f"{c['filled']:.0%} filled, " + ("ready from the start" if c["ready_before"] else "fixed" if c["ready"] else "needs your decision")} for c in status[:72]]
    return _core(cols=cols, big=f"{sum(c['ready'] for c in status)}/{len(status)}", small="columns ready", speech=speech, side=side, say=say, sayId=say_id, size=size, key=key, default=None)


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
            f'<circle cx="{pt[-1][0]:.1f}" cy="{pt[-1][1]:.1f}" r="5" fill="{ACCENT}"/><text x="{pt[-1][0] - 10:.0f}" y="{pt[-1][1] + 4:.0f}" text-anchor="end" fill="{TEXT}" font-size="14">{html.escape(show(v[-1]))}</text>'
            f'<text x="8" y="112" fill="{MUTED}" font-size="12">{t["month"].iloc[0]:%b %Y}</text><text x="352" y="112" text-anchor="end" fill="{MUTED}" font-size="12">{t["month"].iloc[-1]:%b %Y}</text></svg>')


def style(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=8, r=16, t=46 if title else 12, b=8),
                      font=dict(family="IBM Plex Sans, sans-serif", color=MUTED, size=13), title=dict(text=title, font=dict(size=16, color=TEXT)) if title else None,
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(color=TEXT)), colorway=[BAR, "#a6dcff", "#3f6fa8"], bargap=0.28)
    fig.update_xaxes(gridcolor="#06305e", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#06305e", zeroline=False, linecolor=LINE)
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
