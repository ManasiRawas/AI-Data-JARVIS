"""What the analyst takes away: a notebook that reruns everything, a workbook, and a one-page report."""
from __future__ import annotations

import html
import io
import json
from datetime import date

import pandas as pd

from .cleaning import Fix, loader
from .findings import Analysis


def notebook(filename: str, fixes: list[Fix], an: Analysis | None, features: list[str] | None = None, sniff: bool = False, prep: str = "") -> bytes:
    """A runnable Jupyter notebook: load, clean, check the main findings, train the model."""
    cells = []
    md = lambda t: cells.append({"cell_type": "markdown", "metadata": {}, "source": t})  # noqa: E731
    code = lambda t: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t})  # noqa: E731
    md(f"# Analysis of {filename}\nExported from JARVIS on {date.today():%d %b %Y}. Put `{filename}` in the same folder and run every cell.")
    code(f"import numpy as np\nimport pandas as pd\n\n{loader(filename, sniff)}\n{prep}\nprint(df.shape)\ndf.head()")
    on = [f for f in fixes if f.enabled]
    md(f"## Clean\n{len(on)} fixes accepted.")
    for f in on:
        code(f"# {f.title}\n# {f.why}\n{f.code}")
    code("df.info()")
    if an and an.focus:
        f = an.focus
        y = f"(df[{f.column!r}] == {f.positive!r}).astype(float).where(df[{f.column!r}].notna())" if f.kind == "share" else f"df[{f.column!r}]"
        md(f"## What moves it\nFocus: {f.title.lower()}. Overall: {f.show(an.overall)}.")
        code(f"y = {y}\ny.mean()")
        for x in [x for x in an.findings if x.kind == "driver"][:5]:
            c = x.column
            md(f"**{x.title}.** {x.detail} ({x.test}, adjusted p = {x.p:.1g}, effect size {x.strength:.2f})")
            code(f"group = df[{c!r}]\nif pd.api.types.is_numeric_dtype(group) and group.nunique() > 8:\n    group = pd.qcut(group, 5, duplicates='drop')\n"
                 "y.groupby(group, observed=True).agg(['mean', 'size']).sort_values('mean', ascending=False).head(15)")
        if features:
            md("## Predict\nGradient boosting, scored on a quarter of the rows it never saw.")
            est = "Classifier" if f.kind == "share" else "Regressor"
            score = "roc_auc_score(yb, model.predict_proba(Xb)[:, 1])" if f.kind == "share" else "r2_score(yb, model.predict(Xb))"
            code("from sklearn.compose import make_column_transformer\n"
                 f"from sklearn.ensemble import HistGradientBoosting{est}\n"
                 "from sklearn.metrics import r2_score, roc_auc_score\nfrom sklearn.model_selection import train_test_split\n"
                 "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import OrdinalEncoder\n\n"
                 f"features = {features!r}\nX, target = df.loc[y.notna(), features].copy(), y.dropna()\n"
                 "text = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]\nX[text] = X[text].astype(object).fillna('blank').astype(str)\n"
                 f"Xa, Xb, ya, yb = train_test_split(X, target, test_size=0.25, random_state=7{', stratify=target' if f.kind == 'share' else ''})\n"
                 "encode = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, max_categories=60)\n"
                 "model = make_pipeline(make_column_transformer((encode, text), remainder='passthrough'),\n"
                 f"                      HistGradientBoosting{est}(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, random_state=7))\n"
                 f"model.fit(Xa, ya)\nprint('score on unseen rows:', round({score}, 3))")
    code(f"df.to_csv({'cleaned_' + filename.rsplit('.', 1)[0] + '.csv'!r}, index=False)")
    nb = {"cells": [{**c, "id": f"c{i}"} for i, c in enumerate(cells)], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, ensure_ascii=False).encode()


def workbook(clean: pd.DataFrame, fixes: list[Fix], an: Analysis | None) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    log = pd.DataFrame([{"Fix": f.title, "Accepted": "Yes" if f.enabled else "No", "Rows affected": f.rows, "Why": f.why} for f in fixes])
    found = pd.DataFrame([{"Finding": f.title, "Detail": f.detail, "Strength": f.level, "Effect size": round(f.strength, 3), "Test": f.test} for f in (an.findings if an else [])])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        if len(found):
            found.to_excel(w, sheet_name="Findings", index=False)
        clean.head(1_048_000).to_excel(w, sheet_name="Clean data", index=False)
        if len(log):
            log.to_excel(w, sheet_name="Cleaning log", index=False)
        for ws in w.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for i, cell in enumerate(ws[1], 1):
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="0F3A44")
                name = str(cell.value)
                wide = name in ("Finding", "Detail", "Why", "Fix")
                ws.column_dimensions[get_column_letter(i)].width = 60 if wide else min(30, max(12, len(name) + 4))
                if wide:
                    for row in ws.iter_rows(min_row=2, min_col=i, max_col=i):
                        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    return buf.getvalue()


def _bars(an: Analysis, f) -> str:
    t = f.table.head(8)
    top = max(t["value"].abs().max(), 1e-9)
    rows = "".join(f"<tr><td>{html.escape(str(r.group))}</td><td class=b><i style='width:{abs(r.value) / top * 100:.0f}%'></i></td><td class=n>{an.focus.show(r.value)}</td><td class=n>{r.rows:,.0f}</td></tr>"
                   for r in t.itertuples())
    return f"<table><tr><th>{html.escape(f.column.replace('_', ' '))}</th><th></th><th class=n>{'Share' if an.focus.kind == 'share' else 'Average'}</th><th class=n>Rows</th></tr>{rows}</table>"


def report(name: str, rows: int, cols: int, ready: tuple[int, int, int], fixes: list[Fix], an: Analysis | None, verdict: str = "", summary: str = "", source: str = "") -> bytes:
    """A self-contained HTML page that prints cleanly."""
    e = lambda t: html.escape(str(t).replace("_", " "))  # noqa: E731
    out = [f"<h1>{e(name)}</h1><p class=meta>{rows:,} rows, {cols} columns. Prepared with JARVIS, {date.today():%d %B %Y}.{' ' + e(source) if source else ''}</p>"]
    if summary:
        out.append("<h2>Summary</h2>" + "".join(f"<p>{e(x.strip().lstrip('-* ').replace('**', ''))}</p>" for x in summary.split("\n") if x.strip()))
    if an and an.focus:
        out.append(f"<h2>What matters</h2><p>{e(an.focus.title)}: <b>{an.focus.show(an.overall)}</b> overall.</p>")
        for f in an.findings[:6]:
            out.append(f"<section><h3>{e(f.title)}</h3><p>{e(f.detail)} <span class=meta>{f.level} effect; {e(f.test)}.</span></p>{_bars(an, f) if f.kind in ('driver', 'pocket') else ''}</section>")
        if an.no_effect:
            out.append(f"<p><b>No meaningful difference by:</b> {e(', '.join(an.no_effect))}.</p>")
        out.append("<p class=meta>These are differences between groups, not proof of cause. Test a change before acting on it at scale.</p>")
    if verdict:
        out.append(f"<h2>Can it be predicted?</h2><p>{e(verdict)}</p>")
    on = [f for f in fixes if f.enabled]
    out.append(f"<h2>What was cleaned</h2><p>{ready[0]} of {ready[2]} columns were ready to analyse at the start; {ready[1]} are now.</p>")
    if on:
        out.append("<table><tr><th>Fix</th><th class=n>Rows</th><th>Why</th></tr>" + "".join(f"<tr><td>{e(f.title)}</td><td class=n>{f.rows:,}</td><td>{e(f.why)}</td></tr>" for f in on) + "</table>")
    css = ("body{font:16px/1.55 'IBM Plex Sans',system-ui,sans-serif;color:#10272d;max-width:820px;margin:48px auto;padding:0 24px}h1{font-size:2rem;margin:0}h2{margin-top:2.2rem;border-top:2px solid #0f3a44;padding-top:.7rem}"
           "h3{margin:1.6rem 0 .2rem;font-size:1.05rem}.meta{color:#54707a;font-size:.88rem}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.6rem 0}th{text-align:left;color:#54707a;font-weight:500}td,th{padding:5px 8px;border-bottom:1px solid #dde7ea;vertical-align:top}"
           ".n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.b{width:40%}.b i{display:block;height:12px;background:#c9822a;border-radius:0 3px 3px 0}section{break-inside:avoid}")
    return f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>{e(name)}</title><style>{css}</style>{''.join(out)}</html>".encode()
