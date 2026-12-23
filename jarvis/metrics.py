"""
Governed metrics: one definition per business metric, stored in YAML and reviewed like code.

They do two jobs. When a question mentions a metric, its official definition goes into the SQL prompt, so the model
does not make up its own version of "churn rate". And they let JARVIS compute a metric directly, with no model at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from .datastore import DataStore

SAFE_DIM = re.compile(r"^[a-z_]+(\.[a-z_]+)?$")


@dataclass
class Metric:
    name: str
    label: str
    kind: str
    sql: str
    definition: str
    dimensions: dict[str, str]
    synonyms: list[str] = field(default_factory=list)
    format: str = "number"
    better: str = "up"

    def show(self, v: float, delta: bool = False) -> str:
        sign = "+" if delta and v > 0 else "-" if v < 0 else ""
        if self.format == "percent":
            return f"{sign}{abs(v) * 100:.1f}{' pts' if delta else '%'}"
        if self.format == "money":
            return f"{sign}${abs(v):,.0f}"
        return f"{sign}{abs(v):,.2f}" if self.kind == "ratio" else f"{sign}{abs(v):,.0f}"

    def query(self, dims: list[str], start: date, end: date) -> str:
        """The metric's official SQL. Two dimensions are combined into one segment label."""
        for d in dims:
            if d not in self.dimensions:
                raise ValueError(f"{self.name} cannot be split by {d}. Available: {', '.join(self.dimensions)}.")
        cols = [self.dimensions[d] for d in dims] or ["'All'"]
        if any(c != "'All'" and not SAFE_DIM.match(c) for c in cols):
            raise ValueError("Unsafe dimension expression.")
        expr = " || ' · ' || ".join(cols)
        return self.sql.format(dim=expr, start=f"DATE '{start:%Y-%m-%d}'", end=f"DATE '{end:%Y-%m-%d}'")

    def segments(self, store: DataStore, dims: list[str], start: date, end: date) -> pd.DataFrame:
        """num (and den) per segment."""
        df = store.run(self.query(dims, start, end))[1]                                   # same guard as model-written SQL
        if "den" not in df:
            df["den"] = 1.0
        return df.fillna(0).astype({"num": float, "den": float})

    def value(self, store: DataStore, start: date, end: date) -> float:
        d = self.segments(store, [], start, end)
        if d.empty:
            return float("nan")
        return d.num.sum() / d.den.sum() if self.kind == "ratio" else d.num.sum()


class MetricStore:
    def __init__(self, metrics: dict[str, Metric] | None = None):
        self.metrics = metrics or {}

    @classmethod
    def load(cls, path: Path) -> "MetricStore":
        raw = yaml.safe_load(Path(path).read_text())["metrics"]
        return cls({k: Metric(name=k, **v) for k, v in raw.items()})

    def __bool__(self) -> bool:
        return bool(self.metrics)

    def find(self, question: str) -> Metric | None:
        """The metric a question is about: longest matching name wins ('customer satisfaction' beats 'customer')."""
        q, best = question.lower(), (0, None)
        for m in self.metrics.values():
            for s in [m.name.replace("_", " "), *m.synonyms]:
                if len(s) > best[0] and re.search(rf"\b{re.escape(s)}\b", q):
                    best = (len(s), m)
        return best[1]

    def prompt(self, question: str) -> str:
        m = self.find(question)
        if not m:
            return ""
        example = " ".join(m.sql.split()).format(dim=next(iter(m.dimensions.values())), start="DATE '<start>'", end="DATE '<end>'")
        return (f"OFFICIAL METRIC DEFINITION (use it if the question asks for this metric)\n{m.label}: {m.definition}\n"
                f"Reference query by segment: {example}\n")


# ---------- periods ----------
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MONTHS |= {k[:3]: v for k, v in MONTHS.items()}


@dataclass(frozen=True)
class Period:
    start: date
    end: date
    label: str

    def previous(self) -> "Period":
        """The period of the same type just before this one."""
        s = pd.Timestamp(self.start)
        if self.label.startswith("Q"):
            return quarter((s - pd.DateOffset(months=3)).year, ((s - pd.DateOffset(months=3)).month - 1) // 3 + 1)
        if self.label.isdigit():
            return Period(date(s.year - 1, 1, 1), date(s.year - 1, 12, 31), str(s.year - 1))
        p = s - pd.DateOffset(months=1)
        return month(p.year, p.month)


def quarter(y: int, q: int) -> Period:
    s = pd.Timestamp(y, 3 * q - 2, 1)
    return Period(s.date(), (s + pd.offsets.QuarterEnd(0)).date(), f"Q{q} {y}")


def month(y: int, m: int) -> Period:
    s = pd.Timestamp(y, m, 1)
    return Period(s.date(), (s + pd.offsets.MonthEnd(0)).date(), f"{s:%b %Y}")


def find_periods(question: str, default_year: int) -> list[Period]:
    """Quarters, months and years named in a question, in reading order. A missing year means the latest year in the data."""
    out: list[tuple[int, Period]] = []
    for m in re.finditer(r"\bq([1-4])(?:\s*(?:of\s*)?(20\d\d))?\b", question, re.I):
        out.append((m.start(), quarter(int(m[2] or 0) or default_year, int(m[1]))))
    names = "|".join(sorted(MONTHS, key=len, reverse=True))
    for m in re.finditer(rf"\b({names})\b\.?(?:\s+(20\d\d))?", question, re.I):
        if m[1][0].isupper() or m[2]:                           # "May" or "may 2026", but not "may I"
            out.append((m.start(), month(int(m[2] or 0) or default_year, MONTHS[m[1].lower()])))
    if not out:
        out = [(m.start(), Period(date(int(m[1]), 1, 1), date(int(m[1]), 12, 31), m[1])) for m in re.finditer(r"\b(20\d\d)\b", question)]
    seen: dict[str, Period] = {}
    for _, p in sorted(out, key=lambda x: x[0]):
        seen.setdefault(p.label, p)
    return list(seen.values())
