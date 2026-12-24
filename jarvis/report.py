"""Charts for the results of model-written SQL."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

from .sql_agent import ChartSpec

PALETTE = ["#c9822a", "#2aa79b", "#6f8fe8"]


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
