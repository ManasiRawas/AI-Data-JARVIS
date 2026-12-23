"""
Root-cause analysis: which segments explain a change in a metric?

Plain arithmetic, no model involved, so the figures always add up to the real change.

  total metrics  contribution of a segment = its value now - its value before
  ratio metrics  rate effect = (rate now - rate before) x average share of the segment
                 mix effect  = (share now - share before) x (average segment rate - average overall rate)
                 The two effects over all segments add up exactly to the change in the ratio.

It answers "where did the change happen". Why it happened still needs context, which JARVIS takes from the documents.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .datastore import DataStore
from .metrics import Metric, MetricStore, Period, find_periods


@dataclass
class DriverResult:
    metric: Metric
    before: Period
    after: Period
    value_before: float
    value_after: float
    split_by: str                  # the split that isolates the change best
    table: pd.DataFrame            # segment, before, after, contribution, share_of_change, share_of_base
    all_splits: dict[str, pd.DataFrame]

    @property
    def change(self) -> float:
        return self.value_after - self.value_before

    def headline(self) -> str:
        m, t = self.metric, self.table.iloc[0]
        way = "rose" if self.change > 0 else "fell"
        share = f"{t.share_of_change:.0%} of" if t.share_of_change <= 1 else "more than all of"
        return (f"{m.label} {way} from {m.show(self.value_before)} in {self.before.label} to {m.show(self.value_after)} in {self.after.label} "
                f"({m.show(self.change, True)}). {t.segment} accounts for {share} the change with {t.share_of_base:.0%} of the base "
                f"({m.show(t.before)} to {m.show(t.after)}).")

    def facts(self, n: int = 4) -> str:
        rows = "\n".join(f"- {r.segment}: {self.metric.show(r.before)} -> {self.metric.show(r.after)}, contributes {self.metric.show(r.contribution, True)} "
                         f"({r.share_of_change:.0%} of the change)" for r in self.table.head(n).itertuples())
        return f"{self.headline()}\nSplit by {self.split_by}:\n{rows}"


    def full_facts(self) -> str:
        """Facts for the best split and for every single dimension, so claims in a document can be checked."""
        m, parts = self.metric, [self.facts()]
        for name, t in self.all_splits.items():
            if name != self.split_by and " × " not in name:
                parts.append(f"Split by {name}: " + "; ".join(f"{r.segment} {m.show(r.before)} -> {m.show(r.after)}" for r in t.head(6).itertuples()))
        return "\n".join(parts)


def decompose(m: Metric, a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    x = a.merge(b, on="seg", how="outer", suffixes=("0", "1")).fillna(0.0)
    if m.kind == "ratio":
        d0, d1 = x.den0.sum(), x.den1.sum()
        w0, w1 = x.den0 / d0, x.den1 / d1
        r0, r1 = x.num0 / x.den0.replace(0, np.nan), x.num1 / x.den1.replace(0, np.nan)
        r0, r1 = r0.fillna(r1).fillna(0), r1.fillna(r0).fillna(0)         # a new or vanished segment changes the mix, not a rate
        overall = (x.num0.sum() / d0 + x.num1.sum() / d1) / 2
        rate, mix = (r1 - r0) * (w0 + w1) / 2, (w1 - w0) * ((r0 + r1) / 2 - overall)
        out = pd.DataFrame({"segment": x.seg, "before": r0, "after": r1, "rate_effect": rate, "mix_effect": mix, "contribution": rate + mix, "share_of_base": w0})
    else:
        out = pd.DataFrame({"segment": x.seg, "before": x.num0, "after": x.num1, "contribution": x.num1 - x.num0, "share_of_base": x.num0 / x.num0.sum()})
    total = out.contribution.sum()
    out["share_of_change"] = out.contribution / total if total else 0.0
    return out.sort_values("share_of_change", ascending=False, ignore_index=True)


def explain(store: DataStore, m: Metric, before: Period, after: Period) -> DriverResult:
    """Tries every dimension and every pair, and keeps the split whose top segment is most over-represented in the change."""
    v0, v1 = m.value(store, before.start, before.end), m.value(store, after.start, after.end)
    if not np.isfinite([v0, v1]).all() or v0 == v1:
        raise ValueError(f"No change in {m.label} between {before.label} and {after.label} to explain.")
    splits, best = {}, (-np.inf, "")
    dims = list(m.dimensions)
    for combo in [(d,) for d in dims] + list(combinations(dims, 2)):
        t = decompose(m, m.segments(store, list(combo), before.start, before.end), m.segments(store, list(combo), after.start, after.end))
        name = " × ".join(combo)
        splits[name] = t
        top = t.iloc[0]
        # big share of the change from a small share of the base = a useful finding; pairs must earn their extra detail
        focus = (min(top.share_of_change, 1.5) - top.share_of_base) * (1.0 if len(combo) == 1 else 0.9)
        if top.share_of_change >= 0.2 and focus > best[0]:
            best = (focus, name)
    name = best[1] or dims[0]
    return DriverResult(m, before, after, v0, v1, name, splits[name], splits)


def from_question(q: str, store: DataStore, metrics: MetricStore) -> DriverResult | None:
    """Reads the metric and the periods from the question. Returns None when either is missing, instead of guessing."""
    m = metrics.find(q)
    if not m:
        return None
    last = max((df[c].max() for df in store.tables.values() for c in df if pd.api.types.is_datetime64_any_dtype(df[c])), default=None)
    ps = find_periods(q, last.year if last is not None else 2026)
    if not ps:
        return None
    pair = sorted(ps[:2], key=lambda p: p.start) if len(ps) > 1 else [ps[0].previous(), ps[0]]
    try:
        return explain(store, m, *pair)
    except ValueError:
        return None
