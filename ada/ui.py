"""How ADA looks: the dataset core, the page styles and the chart style."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit.components.v1 as components

INK, PANEL, LINE, TEXT, MUTED = "#04060c", "#0a1226", "#1c2c58", "#eaf0ff", "#9fb0da"
ACCENT, GOOD, WORSE, QUIET, BAR = "#7ea2ff", "#7ea2ff", "#ef7d6b", "#2b4080", "#3a6cff"

CSS = f"""
<style>
.block-container{{padding-top:2.6rem;max-width:1400px}}.stApp{{background:radial-gradient(1100px 700px at 24% 22%,#0a1840 0%,#04060c 62%)}}
[data-testid=stHeader]{{background:transparent}}[data-testid=stFileUploaderDropzoneInstructions]{{display:none}}
.mark{{font-family:'Chakra Petch',sans-serif;font-weight:600;font-size:2.3rem;letter-spacing:.14em;color:{TEXT};line-height:1.1}}
.mark{{padding-bottom:6px}}[data-testid=stButtonGroup] button{{padding:.5rem 1.15rem;font-size:1rem}}
.mark small{{display:block;font:400 .86rem 'IBM Plex Sans',sans-serif;letter-spacing:0;color:{MUTED};margin-top:2px}}
.say{{font-size:1.24rem;line-height:1.6;max-width:62ch}} .say b{{color:{ACCENT};font-weight:600}}
.find{{border-top:1px solid {LINE};padding:20px 0 14px;display:grid;grid-template-columns:2.2rem minmax(0,1.15fr) minmax(0,1fr);gap:6px 22px}}
.find .no{{font-family:'Chakra Petch',sans-serif;font-size:1.5rem;color:{ACCENT};line-height:1.2}}
.find h4{{margin:0;padding:0;font:500 1.14rem/1.4 'IBM Plex Sans',sans-serif;color:{TEXT}}} .find p{{margin:.45rem 0 0;color:{MUTED};font-size:.93rem;line-height:1.5}}
.bars{{width:100%;border-collapse:collapse;font-size:.86rem}} .bars td{{padding:3px 6px;border:0;color:{MUTED};vertical-align:middle}}
.bars td:first-child{{white-space:nowrap;max-width:150px;overflow:hidden;text-overflow:ellipsis}} .bars td.t{{width:55%}} .bars td.v{{text-align:right;font-family:'IBM Plex Mono',monospace;color:{TEXT};white-space:nowrap}}
.bars i{{display:block;height:10px;border-radius:0 3px 3px 0;background:{QUIET}}} .bars tr.hot i{{background:{BAR}}} .bars tr.hot td:first-child{{color:{TEXT}}}
.note{{color:{MUTED};font-size:.93rem;line-height:1.55;max-width:75ch}}
.tag{{display:inline-block;border:1px solid {LINE};border-radius:3px;padding:1px 8px;font-size:.8rem;color:{MUTED}}}
.src{{border-left:2px solid {ACCENT};padding:4px 12px;margin:8px 0;font-size:.9rem;color:{MUTED}}} .src b{{color:{TEXT}}}
.big{{font-family:'Chakra Petch',sans-serif;font-size:3rem;line-height:1;color:{ACCENT}}}
@media(max-width:720px){{.find{{grid-template-columns:1.6rem minmax(0,1fr)}}.find .viz{{grid-column:1/-1}}.say{{font-size:1.05rem}}}}
[data-testid=stButtonGroup] button[aria-checked=true] *{{color:#fff!important}}[data-testid=stButtonGroup] button[aria-checked=true]{{background:#1b3fb8!important}}
</style>"""


def pretty(t: str) -> str:
    return str(t).replace("_", " ")


def safe(t: str) -> str:
    """Text that is about to pass through Markdown: no accidental LaTeX."""
    return str(t).replace("$", "\\$")


_core = components.declare_component("ada_core", path=str(Path(__file__).parent / "core"))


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
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(color=TEXT)), colorway=[BAR, "#a9c0ff", "#5b6fa8"], bargap=0.28)
    fig.update_xaxes(gridcolor="#121d3c", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#121d3c", zeroline=False, linecolor=LINE)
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
