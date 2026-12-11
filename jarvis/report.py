"""Charts for SQL results, and the downloadable PDF insights report."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
import plotly.express as px

from .profiling import PALETTE, Profile
from .sql_agent import ChartSpec


def chart_for(df: pd.DataFrame, spec: ChartSpec):
    """Draw the model's chart suggestion, but only with columns that really exist; else pick a safe default."""
    if df.empty or len(df) < 2:
        return None
    cols = list(df.columns)
    x = spec.x if spec.x in cols else None
    y = spec.y if spec.y in cols else None
    color = spec.color if spec.color in cols else None
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not x:
        x = next((c for c in cols if c not in num), cols[0])
    if not y:
        y = next((c for c in reversed(num) if c != x), None)
    if not y:
        return None
    t = spec.type if spec.type != "none" else ("line" if pd.api.types.is_datetime64_any_dtype(df[x]) else "bar")
    kw = dict(color_discrete_sequence=PALETTE, title=spec.title or f"{y} by {x}")
    fig = {"line": lambda: px.line(df, x=x, y=y, color=color, markers=True, **kw),
           "scatter": lambda: px.scatter(df, x=x, y=y, color=color, **kw),
           "pie": lambda: px.pie(df, names=x, values=y, **kw)}.get(t, lambda: px.bar(df, x=x, y=y, color=color, **kw))()
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=380, template="plotly_white")
    return fig


def pdf_report(profiles: list[Profile], narrative: str | None = None) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, title="JARVIS insights report")
    flow = [Paragraph("JARVIS - Automated Insights Report", ss["Title"]),
            Paragraph(f"Generated {datetime.now():%d %b %Y %H:%M}", ss["Normal"]), Spacer(1, 10)]
    if narrative:
        flow += [Paragraph("Executive summary", ss["Heading2"])]
        flow += [Paragraph(p.replace("**", ""), ss["BodyText"]) for p in narrative.split("\n") if p.strip()]
    for p in profiles:
        flow += [Paragraph(f"Table: {p.name}", ss["Heading2"]),
                 Paragraph(f"{p.rows:,} rows × {p.cols} columns · data quality score {p.quality_score}/100", ss["Normal"]),
                 Spacer(1, 6)]
        if p.findings:
            flow += [Paragraph("Findings", ss["Heading3"])] + [Paragraph("• " + f.replace("`", ""), ss["BodyText"]) for f in p.findings]
        if p.issues:
            flow += [Paragraph("Data-quality issues", ss["Heading3"])] + [Paragraph("• " + i.replace("`", ""), ss["BodyText"]) for i in p.issues]
        t = p.columns[["column", "type", "missing_pct", "unique"]].astype(str).values.tolist()
        flow += [Spacer(1, 6), Table([["Column", "Type", "Missing %", "Unique"]] + t, hAlign="LEFT",
                                     style=[("GRID", (0, 0), (-1, -1), 0.3, "#aaaaaa"), ("BACKGROUND", (0, 0), (-1, 0), "#e0e7ff"),
                                            ("FONTSIZE", (0, 0), (-1, -1), 8)]), Spacer(1, 12)]
    doc.build(flow)
    return buf.getvalue()
