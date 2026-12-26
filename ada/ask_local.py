"""
Answer everyday questions about one table without an AI model.

The question is matched against the table's own columns and values and turned into one
SQL query, which goes through the same SQL guard as model-written SQL. It always says
how it read the question and which words it did not use, so a misreading is visible.
Anything it cannot read is left to the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .cleaning import is_id, is_number, is_text
from .datastore import DataStore
from .findings import Focus, date_columns

MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
STOP = set("""a an the of in on for to is are was were be been do does did me my we our you i it its this that these those there and or with have has had
    show tell give find list what which who where when how please can could would many much number count counts total row rows record records people customers
    orders items average mean typical median sum highest lowest most least maximum minimum max min biggest smallest largest top bottom best worst more less than over under above below at between
    by per each every across split broken down breakdown group grouped compare compared vs versus from percentage percent share proportion rate ratio trend time month monthly week weekly year yearly
    quarter quarterly day daily change changed changes relationship correlation correlated related link linked relate table data dataset column columns field fields all any not value values about looks look like distribution distributed spread
    missing blank blanks empty null describe summary summarise summarize equal equals exactly only just their they them""".split())


@dataclass
class LocalAnswer:
    text: str
    read_as: str
    sql: str = ""
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    chart: str = "none"        # bar, line, scatter, none
    x: str = ""
    y: str = ""
    unused: list[str] = field(default_factory=list)
    share: bool = False


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _lit(v) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def _stem(w: str) -> str:
    return re.sub(r"(ies)$", "y", w) if w.endswith("ies") else w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _words(t: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", t.lower())]


class Reader:
    def __init__(self, df: pd.DataFrame, focus: Focus | None = None, aliases: dict[str, str] | None = None):
        self.df, self.focus = df, focus
        phrases: dict[tuple, str] = {}
        for c in df.columns:
            phrases[tuple(_words(c.replace("_", " ")))] = c
        singles: dict[str, set] = {}
        for k, c in list(phrases.items()):
            for w in k:
                if len(w) > 2 and w not in STOP and _stem(w) not in STOP:
                    singles.setdefault(w, set()).add(c)
        for w, cs in singles.items():
            if len(cs) == 1:
                phrases.setdefault((w,), next(iter(cs)))
        for a, c in (aliases or {}).items():
            if c in df.columns:
                phrases[tuple(_words(a))] = c
        self.phrases = sorted(phrases.items(), key=lambda kv: -len(kv[0]))
        self.values: list[tuple[tuple, str, object]] = []
        for c in df.columns:
            if is_text(df[c]) and not is_id(df[c], c) and df[c].nunique() <= 300:
                for v in df[c].dropna().unique():
                    w = tuple(_words(str(v).replace("_", " ")))
                    if w and not (len(w) == 1 and (w[0] in STOP or w[0].isdigit() or len(w[0]) < 3)):
                        self.values.append((w, c, v))
        self.values.sort(key=lambda t: -len(t[0]))

    def _find(self, tokens: list[str], phrase: tuple, used: list[bool]) -> int | None:
        n = len(phrase)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i:i + n]) == phrase and not any(used[i:i + n]):
                return i
        return None


def _cond(words: list[str]) -> str:
    """'where city is Pune, in November 2026'"""
    when = [w[3:] for w in words if w.startswith("in ")]
    what = [w for w in words if not w.startswith("in ")]
    return ", ".join(([f"where {' and '.join(what)}"] if what else []) + ([f"in {' '.join(sorted(when, key=lambda w: w[0].isdigit()))}"] if when else []))


def _title(c: str) -> str:
    return c.replace("_", " ")


def read(question: str, df: pd.DataFrame, store: DataStore, table: str, focus: Focus | None = None, aliases: dict[str, str] | None = None, raw_df: pd.DataFrame | None = None) -> LocalAnswer | None:
    """Return an answer, or None when the question is not one this reader handles."""
    q = question.lower().strip()
    if re.search(r"\bwhy\b|\bshould\b|\brecommend|\bpredict|\bforecast|\bpolicy\b", q):
        return None
    r = Reader(df, focus, aliases)
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", q)
    tokens = [_stem(w) for w in raw]
    used = [False] * len(tokens)
    cols: list[tuple[int, str]] = []
    where, words = [], []

    dates = date_columns(df)
    # values first ("Full time course"), then columns
    hits: dict[str, list] = {}
    for phrase, c, v in r.values:
        i = r._find(tokens, phrase, used)
        if i is not None:
            if any(tuple(tokens[i:i + len(phrase)]) == p and len(p) >= len(phrase) for p, _ in r.phrases):
                continue
            used[i:i + len(phrase)] = [True] * len(phrase)
            hits.setdefault(c, []).append(v)
    for phrase, c in r.phrases:
        i = r._find(tokens, phrase, used)
        while i is not None:
            used[i:i + len(phrase)] = [True] * len(phrase)
            cols.append((i, c))
            i = r._find(tokens, phrase, used)
    cols.sort()

    for c, vs in hits.items():
        if len(vs) > 1:
            where.append(f"{_q(c)} IN ({', '.join(_lit(v) for v in vs)})")
        else:
            where.append(f"{_q(c)} = {_lit(vs[0])}")
        words.append(f"{_title(c)} is {' or '.join(str(v) for v in vs)}")
    # "experience over 10", "between 5 and 10"
    filtered = set()
    ops = {"over": ">", "above": ">", "more than": ">", "greater than": ">", "at least": ">=", "under": "<", "below": "<", "less than": "<", "at most": "<="}
    for m in re.finditer(r"\b(over|above|more than|greater than|at least|under|below|less than|at most)\s+([\d.,]+)", q):
        pos = len(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", q[:m.start()]))
        near = sorted(((abs(i - pos), c) for i, c in cols if is_number(df[c])), key=lambda t: t[0])
        if near:
            c, v = near[0][1], float(m.group(2).replace(",", "").rstrip("."))
            where.append(f"{_q(c)} {ops[m.group(1)]} {v:g}")
            words.append(f"{_title(c)} {m.group(1)} {v:g}")
            filtered.add(c)
    if dates:
        d = _q(dates[0])
        years = [t for t in tokens if re.fullmatch(r"(19|20)\d\d", t)]
        months = [t for t in raw if t in MONTHS and (t != "may" or re.search(r"\b(in|for|during) may\b", q))]
        if years:
            where.append(f"year({d}) IN ({', '.join(sorted(set(years)))})")
            words.append("in " + " or ".join(sorted(set(years))))
        if months:
            where.append(f"month({d}) IN ({', '.join(str(MONTHS[m]) for m in dict.fromkeys(months))})")
            words.append("in " + " or ".join(m.title() for m in dict.fromkeys(months)))
        used = [u or tokens[i] in years or raw[i] in months for i, u in enumerate(used)]
    unused = [w for w, t, u in zip(raw, tokens, used) if not u and w not in STOP and t not in STOP and not re.fullmatch(r"[\d.]+", w)]

    names = [c for _, c in cols if c not in filtered]
    names = list(dict.fromkeys(names))
    cond = f" WHERE {' AND '.join(where)}" if where else ""
    scope = f", only {_cond(words)}" if words else ""
    t = _q(table)
    noun = focus.noun if focus else "rows"
    numeric = [c for c in names if is_number(df[c]) and not is_id(df[c], c)]

    def run(sql):
        return store.run(sql)

    # ---- blanks ----
    if re.search(r"\b(missing|blanks?|empty|nulls?)\b", q) and not names:
        raw_df = df if raw_df is None else raw_df
        b = (raw_df.isna().sum().rename("blanks").rename_axis("column").reset_index()).query("blanks > 0").sort_values("blanks", ascending=False, ignore_index=True)
        text = f"{len(b)} column{'s have' if len(b) > 1 else ' has'} blanks. The worst is **{b['column'][0]}** with {b['blanks'][0]:,} ({b['blanks'][0] / len(raw_df):.1%} of rows)." if len(b) else "No column has blanks."
        return LocalAnswer(text, "blank cells in each column of the original file", "", b, "bar", "column", "blanks", unused)

    # ---- relationship ----
    if re.search(r"\b(correlat\w*|relationship|related|relate|link(ed)?)\b", q) and len(numeric) >= 2:
        a, b = numeric[:2]
        sql, out = run(f"SELECT corr({_q(a)}, {_q(b)}) AS correlation, count(*) AS n_rows FROM {t}{cond}")
        v = float(out.iloc[0, 0])
        size = "almost no" if abs(v) < 0.1 else "a weak" if abs(v) < 0.3 else "a moderate" if abs(v) < 0.6 else "a strong"
        return LocalAnswer(f"There is **{size}{'' if size == 'almost no' else ' positive' if v > 0 else ' negative'} link** between {_title(a)} and {_title(b)} (correlation {v:.2f}).",
                           f"correlation of {_title(a)} with {_title(b)}{scope}", sql, out, "none", unused=unused)

    # ---- what is measured ----
    agg = ("median" if re.search(r"\bmedian\b", q) else "avg" if re.search(r"\b(average|mean|typical|avg)\b", q) else "sum" if re.search(r"\b(total|sum)\b", q) else None)
    want_share = bool(re.search(r"\b(percent(age)?|share|proportion|rate|ratio)\b|%", q))
    ranked = re.search(r"\b(highest|most|largest|biggest|top|best|max(imum)?|lowest|least|smallest|bottom|worst|min(imum)?|fewest)\b", q)
    asc = bool(ranked and re.search(r"\b(lowest|least|smallest|bottom|worst|min(imum)?|fewest)\b", q))
    trend = re.search(r"\b(trend|over time|month\w*|week\w*|quarter\w*|year(ly)?|daily|per day)\b", q) if dates else None
    counting = bool(re.search(r"\b(how many|number of|count)\b", q))

    measure, unit_share, label = None, False, ""
    fcol = focus.column if focus else None
    use_focus = fcol in names and focus.kind == "share"
    if use_focus:
        names = [c for c in names if c != fcol]
        numeric = [c for c in numeric if c != fcol]
        pos = _lit(focus.positive) if not is_number(df[fcol]) else f"{focus.positive:g}"
        if counting and not want_share:
            where.append(f"{_q(fcol)} = {pos}")
            cond = f" WHERE {' AND '.join(where)}"
            measure, label = "count(*)", f"number of {noun} that {focus.phrase}"
        else:
            measure, unit_share, label = f"avg(CASE WHEN {_q(fcol)} = {pos} THEN 1.0 WHEN {_q(fcol)} IS NOT NULL THEN 0.0 END)", True, f"share of {noun} that {focus.phrase}"
    target = None
    if measure is None and numeric and not counting and not want_share:
        by = re.search(r"\b(by|per|across|for each|for every)\b", q)
        after = len(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", q[:by.start()])) if by else 10**6
        first = [c for i, c in cols if c in numeric and i < after]
        target = first[0] if first else (numeric[0] if agg else None)
    if target:
        fn = agg or ("avg" if len(names) > 1 or trend else None)
        if fn is None and ranked:
            fn = "min" if asc else "max"
        fn = fn or "avg"
        measure = f"{fn}({_q(target)})"
        label = {"avg": "average", "sum": "total", "median": "median", "max": "highest", "min": "lowest"}[fn] + " " + _title(target)
        names = [c for c in names if c != target]
    if measure is None:
        if want_share and hits and not names:
            sql, out = run(f"SELECT avg(CASE WHEN {' AND '.join(where)} THEN 1.0 ELSE 0.0 END) AS share, count(*) AS n_rows FROM {t}")
            return LocalAnswer(f"**{out.iloc[0, 0]:.1%}** of {noun} ({' and '.join(words)}).", f"share of all {noun} where {' and '.join(words)}", sql, out, unused=unused, share=True)
        if not (counting or names or hits or trend or where):
            return None
        if not (counting or names or trend) and len(unused) > 0:
            return None
        measure, label = "count(*)", f"number of {noun}"
        if want_share and names:
            measure, unit_share, label = "count(*) * 1.0 / sum(count(*)) OVER ()", True, f"share of {noun}"

    fmt = (lambda v: "no data" if pd.isna(v) else f"{v:.1%}") if unit_share else (lambda v: "no data" if pd.isna(v) else f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}")

    # ---- trend ----
    if trend:
        unit = "week" if "week" in trend.group(0) else "quarter" if "quarter" in trend.group(0) else "year" if "year" in trend.group(0) else "day" if "da" in trend.group(0) else "month"
        d = _q(dates[0])
        also = f"{' AND ' if where else ' WHERE '}{d} IS NOT NULL"
        sql, out = run(f"SELECT date_trunc('{unit}', {d}) AS {unit}, {measure} AS value, count(*) AS n_rows FROM {t}{cond}{also} GROUP BY 1 ORDER BY 1")
        if out.empty:
            return LocalAnswer("No rows match.", f"{label} by {unit}{scope}", sql, out, unused=unused)
        hi, lo = out.loc[out["value"].idxmax()], out.loc[out["value"].idxmin()]
        shape = {"year": "%Y", "month": "%b %Y"}.get(unit, "%d %b %Y")
        return LocalAnswer(f"The {label} peaked at **{fmt(hi['value'])}** in {hi[unit]:{shape}} and was lowest at **{fmt(lo['value'])}** in {lo[unit]:{shape}}. The latest {unit} is {fmt(out['value'].iloc[-1])}; the most recent one may be incomplete.",
                           f"{label} by {unit}{scope}", sql, out, "line", unit, "value", unused, unit_share)

    # ---- grouped ----
    if names:
        g = names[0]
        binned = is_number(df[g]) and df[g].nunique() > 30
        if binned:
            lo, hi = df[g].min(), df[g].max()
            step = float(f"{(hi - lo) / 10:.1g}") or 1
            expr = f"floor({_q(g)} / {step:g}) * {step:g}"
        else:
            expr = _q(g)
        m = re.search(r"\b(?:top|bottom|best|worst|first)\s+(\d+)", q)
        n = int(m.group(1)) if m else 25
        order = "1" if (binned or is_number(df[g])) and not ranked else f"value {'ASC' if asc else 'DESC'}"
        small = max(1, min(30, int(len(df) * 0.002))) if measure != "count(*)" and not measure.startswith(("count", "sum")) else 1
        having = f" HAVING count(*) >= {small}" if small > 1 else ""
        sql, out = run(f"SELECT {expr} AS {_q(g)}, {measure} AS value, count(*) AS n_rows FROM {t}{cond} GROUP BY 1{having} ORDER BY {order} NULLS LAST LIMIT {n}")
        if out.empty:
            return LocalAnswer("No rows match.", f"{label} by {_title(g)}{scope}", sql, out, unused=unused)
        lead = out.loc[out["value"].idxmin() if asc else out["value"].idxmax()]
        other = out.loc[out["value"].idxmax() if asc else out["value"].idxmin()]
        name = lambda v: "blank" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v)  # noqa: E731
        text = f"**{name(lead[g])}** has the {'lowest' if asc else 'highest'} {label}: **{fmt(lead['value'])}**."
        if len(out) > 1:
            text += f" {'Highest' if asc else 'Lowest'} {'shown' if len(out) == n else 'of the ' + str(len(out)) + ' groups'} is {name(other[g])} at {fmt(other['value'])}."
        if small > 1:
            text += f" Groups with fewer than {small} rows are left out."
        return LocalAnswer(text, f"{label} by {_title(g)}{scope}", sql, out, "bar", g, "value", unused, unit_share)

    # ---- one number ----
    sql, out = run(f"SELECT {measure} AS value, count(*) AS n_rows FROM {t}{cond}")
    v = out.iloc[0, 0]
    extra = f" That is {v / len(df):.1%} of all {noun}." if measure == "count(*)" and cond and len(df) else ""
    return LocalAnswer(f"The {label} is **{fmt(v)}**{(' ' + _cond(words)) if words else ''}.{extra}", label + scope, sql, out, unused=unused, share=unit_share)
