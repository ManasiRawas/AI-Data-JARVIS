"""
What is different? Compares two sets of rows, column by column.

The two sets can be two periods, two groups, or this month's file against last month's. Every
column gets one effect size, so a difference in a number and a difference in a category can be ranked together.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ada.cleaning import is_id, is_number


@dataclass
class Change:
    column: str
    kind: str                   # "average" or "share"
    a: float
    b: float
    size: float                 # standardised difference: 0.2 small, 0.5 medium, 0.8 large
    value: str = ""             # the category whose share moved most
    table: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def level(self) -> str:
        return "Large" if self.size >= 0.5 else "Medium" if self.size >= 0.2 else "Small"


@dataclass
class Comparison:
    rows_a: int
    rows_b: int
    changes: list[Change]
    same: list[str]
    only_a: list[str]
    only_b: list[str]


def _filled(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("blank").astype(str)


def compare(a: pd.DataFrame, b: pd.DataFrame, skip: tuple[str, ...] = ()) -> Comparison:
    changes, same = [], []
    for c in [c for c in a.columns if c in b.columns and c not in skip]:
        x, y = a[c], b[c]
        if pd.api.types.is_datetime64_any_dtype(x) or is_id(x, c):
            continue
        if is_number(x) and is_number(y) and max(x.nunique(), y.nunique()) > 2:
            x, y = x.dropna().astype(float), y.dropna().astype(float)
            if len(x) < 5 or len(y) < 5:
                continue
            spread = np.sqrt((x.var() + y.var()) / 2)
            d = abs(y.mean() - x.mean()) / spread if spread > 0 else 0.0
            noise = 2.6 * np.sqrt(1 / len(x) + 1 / len(y))            # could this gap be chance?
            change = Change(c, "average", float(x.mean()), float(y.mean()), float(d))
        else:
            p, q = _filled(x).value_counts(normalize=True), _filled(y).value_counts(normalize=True)
            t = pd.DataFrame({"a": p, "b": q}).fillna(0.0)
            if len(t) > 200 or len(t) < 2:
                continue
            h = (2 * np.arcsin(np.sqrt(t["b"].clip(0, 1))) - 2 * np.arcsin(np.sqrt(t["a"].clip(0, 1)))).abs()
            top = h.idxmax()
            noise = 2.6 * np.sqrt(1 / len(x) + 1 / len(y)) * (1 + 0.12 * min(len(t), 20))
            table = t.assign(gap=(t["b"] - t["a"]).abs()).sort_values("gap", ascending=False).head(8).rename_axis("value").reset_index()
            change = Change(c, "share", float(t.at[top, "a"]), float(t.at[top, "b"]), float(h[top]), str(top), table)
        (changes if change.size > max(noise, 0.05) else same).append(change)
    changes.sort(key=lambda z: -z.size)
    return Comparison(len(a), len(b), changes, [z.column for z in same], [c for c in a.columns if c not in b.columns], [c for c in b.columns if c not in a.columns])
