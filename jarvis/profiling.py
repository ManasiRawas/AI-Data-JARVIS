"""
Automatic profiling for any table: types, missing values, duplicates, outliers,
skew, high-cardinality text, constant columns and strong correlations. Produces
data-quality issues and plain-English findings without needing an AI key.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.express as px

PALETTE = ["#4f46e5", "#06b6d4", "#f59e0b", "#ef4444", "#10b981", "#8b5cf6", "#ec4899", "#64748b"]


@dataclass
class Profile:
    name: str
    rows: int
    cols: int
    columns: pd.DataFrame
    issues: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    correlations: pd.DataFrame = field(default_factory=pd.DataFrame)
    duplicates: int = 0

    @property
    def quality_score(self) -> int:
        """100 minus penalties for missing cells, duplicate rows and flagged issues."""
        missing = float(self.columns["missing_pct"].mean()) if len(self.columns) else 0
        dup = self.duplicates / max(self.rows, 1) * 100
        return int(max(0, round(100 - missing * 1.5 - dup * 2 - 3 * len(self.issues))))


def kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "id-like" if s.nunique() > 0.9 * max(len(s), 1) else "categorical"


def profile(name: str, df: pd.DataFrame) -> Profile:
    rows = []
    issues, findings = [], []
    for c in df.columns:
        s = df[c]
        k = kind(s)
        miss = s.isna().mean() * 100
        r = {"column": c, "type": k, "missing_pct": round(miss, 1), "unique": int(s.nunique())}
        if k == "numeric":
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            out = int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
            r.update(mean=round(s.mean(), 2), median=round(s.median(), 2), min=s.min(), max=s.max(),
                     outliers=out, skew=round(float(s.skew()), 2) if s.notna().sum() > 2 else 0)
            if out:
                issues.append(f"`{c}` has {out:,} extreme outliers (beyond 3×IQR).")
            if abs(r["skew"]) > 2:
                findings.append(f"`{c}` is heavily skewed (skew {r['skew']}): the median ({r['median']:,}) "
                                f"describes a typical row better than the mean ({r['mean']:,}).")
        elif k == "categorical":
            top = s.value_counts(normalize=True)
            if len(top):
                r.update(top_value=str(top.index[0]), top_share=round(top.iloc[0] * 100, 1))
                if top.iloc[0] > 0.95 and s.nunique() > 1:
                    issues.append(f"`{c}` is almost constant ({top.iloc[0]:.0%} is '{top.index[0]}').")
        elif k == "datetime":
            r.update(min=s.min(), max=s.max())
            findings.append(f"`{c}` spans {s.min():%d %b %Y} to {s.max():%d %b %Y}.")
        if s.nunique() <= 1:
            issues.append(f"`{c}` has a single value and adds no information.")
        if miss > 30 and not (k == "datetime" and miss < 100):
            issues.append(f"`{c}` is {miss:.0f}% missing.")
        elif miss > 30:
            findings.append(f"`{c}` is empty for {miss:.0f}% of rows (often expected, e.g. a date that only some rows have).")
        rows.append(r)
    dups = int(df.duplicated().sum())
    if dups:
        issues.append(f"{dups:,} fully duplicated rows.")
    num = df.select_dtypes("number")
    corr = num.corr() if num.shape[1] > 1 else pd.DataFrame()
    if not corr.empty:
        pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
        for (a, b), v in pairs[pairs.abs() > 0.6].sort_values(key=abs, ascending=False).head(3).items():
            findings.append(f"`{a}` and `{b}` are strongly {'positively' if v > 0 else 'negatively'} correlated (r = {v:.2f}).")
    cols = pd.DataFrame(rows)
    for c in ("min", "max"):  # mixed numbers and dates -> display strings
        if c in cols:
            cols[c] = cols[c].map(lambda v: "" if pd.isna(v) else (f"{v:%Y-%m-%d}" if hasattr(v, "strftime") else f"{v:g}"))
    return Profile(name, len(df), df.shape[1], cols, issues, findings, corr, dups)


def auto_charts(df: pd.DataFrame, max_charts: int = 6) -> list:
    """Pick sensible default charts for any table."""
    figs = []
    kinds = {c: kind(df[c]) for c in df.columns}
    dt = [c for c, k in kinds.items() if k == "datetime"]
    num = [c for c, k in kinds.items() if k == "numeric"]
    cat = [c for c, k in kinds.items() if k == "categorical" and 1 < df[c].nunique() <= 30]
    if dt:
        t = df.set_index(dt[0]).sort_index().resample("MS").size().rename("rows").reset_index()
        figs.append(px.line(t, x=dt[0], y="rows", title=f"Rows per month by {dt[0]}", color_discrete_sequence=PALETTE))
    for c in cat[:2]:
        v = df[c].value_counts().head(15).rename_axis(c).reset_index(name="count")
        figs.append(px.bar(v, x=c, y="count", title=f"{c} breakdown", color_discrete_sequence=PALETTE))
    for c in num[:2]:
        figs.append(px.histogram(df, x=c, nbins=40, title=f"Distribution of {c}", color_discrete_sequence=PALETTE))
    if cat and num:
        g = df.groupby(cat[0])[num[0]].mean().sort_values(ascending=False).head(15).reset_index()
        figs.append(px.bar(g, x=cat[0], y=num[0], title=f"Average {num[0]} by {cat[0]}", color_discrete_sequence=PALETTE[1:]))
    for f in figs:
        f.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=330, template="plotly_white")
    return figs[:max_charts]
