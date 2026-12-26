"""
Rank what matters in a table around one focus column.

For every other column: does the focus really differ between its groups (chi-squared
for a share, Kruskal-Wallis for an average), and by how much (Cramer's V or eta)?
P-values are corrected for testing many columns at once. The strongest combined
segment is found on one half of the rows and its size is reported from the other half,
so it is not just the luckiest corner of the data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .cleaning import is_id, is_number, is_text, snake

MAX_ROWS = 100_000
SENSITIVE = r"(^|_)(gender|sex|race|ethnic\w*|religion|caste|marital\w*|disab\w*|age|nationality|pregnan\w*)(_|$)"
LIKELY = [r"target|outcome|label|churn\w*|convert\w*|attrition|default\w*|fraud\w*|returned|cancel\w*|left|survived|response|clicked",
          r"profit|revenue|sales|amount|price|margin|salary|income|spend|cost|value|score|rating"]


@dataclass
class Focus:
    column: str
    kind: str                 # "share" (yes/no column) or "average" (number)
    positive: object = None
    phrase: str = ""          # "are looking to change jobs"
    noun: str = "rows"

    def values(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column]
        return (s == self.positive).astype(float).where(s.notna()) if self.kind == "share" else s.astype(float)

    def show(self, v: float) -> str:
        if pd.isna(v):
            return "no data"
        if self.kind == "share":
            return f"{v:.1%}" if v < 0.1 else f"{v:.0%}"
        return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}" if abs(v) >= 10 else f"{v:,.2f}"

    @property
    def title(self) -> str:
        return f"Share of {self.noun} that {self.phrase}" if self.kind == "share" else f"Average {self.column}"

    def say(self, v: float, where: str) -> str:
        return f"{self.show(v)} of {self.noun} {where} {self.phrase}" if self.kind == "share" else f"{self.column} averages {self.show(v)} for {self.noun} {where}"


@dataclass
class Finding:
    title: str
    detail: str
    column: str
    strength: float
    p: float = 0.0
    kind: str = "driver"      # driver, pocket, trend, pair, balance
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    test: str = ""

    @property
    def level(self) -> str:
        return "Strong" if self.strength >= 0.3 else "Moderate" if self.strength >= 0.1 else "Weak"


def num(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.4g}"


def focus_for(df: pd.DataFrame, column: str, phrase: str = "", noun: str = "rows") -> Focus | None:
    s = df[column].dropna()
    vals = list(s.unique())
    if len(vals) == 2:
        yes = [v for v in vals if str(v).strip().lower() in {"1", "1.0", "true", "yes", "y"}]
        pos = yes[0] if yes else s.value_counts().index[-1]
        shown = f"{pos:g}" if is_number(s) else str(pos)
        return Focus(column, "share", pos, phrase or f"have {column} = {shown}", noun)
    if is_number(df[column]) and len(vals) > 2 and not is_id(df[column], column):
        return Focus(column, "average", noun=noun)
    return None


def focus_options(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if focus_for(df, c) is not None]


def guess_focus(df: pd.DataFrame) -> str | None:
    options = focus_options(df)
    for pattern in LIKELY:
        for c in options:
            if re.search(rf"(^|_)({pattern})(_|$)", snake(c)):
                return c
    shares = [c for c in options if df[c].nunique() == 2]
    return next(iter([c for c in options if c not in shares] + shares), None)


def groups(df: pd.DataFrame, column: str, bins: int = 5) -> pd.Series | None:
    """Turn any column into at most a couple of dozen comparable groups. Blanks are a group of their own."""
    s = df[column]
    if pd.api.types.is_datetime64_any_dtype(s) or is_id(s, column):
        return None
    if is_number(s) and s.nunique() > 8:
        cut = pd.qcut(s, bins, duplicates="drop")
        cats = cut.cat.categories
        if len(cats) < 2:
            return None
        names, low = [], s.min()
        for iv in cats:
            hi = s[s <= iv.right].max()
            names.append(f"{num(low)} to {num(hi)}" if low != hi else f"{num(low)}")
            above = s[s > iv.right]
            low = above.min() if len(above) else hi
        return cut.cat.rename_categories(names).astype(pd.CategoricalDtype([*names, "blank"], ordered=True)).fillna("blank").cat.remove_unused_categories()
    if is_number(s):
        order = [f"{v:g}" for v in sorted(s.dropna().unique())]
        g = s.map(lambda v: "blank" if pd.isna(v) else f"{v:g}")
        return g.astype(pd.CategoricalDtype([*order, "blank"], ordered=True)).cat.remove_unused_categories()
    g = s.astype("string").fillna("blank").astype(object)
    if g.nunique() > 200 and g.value_counts(normalize=True).head(20).sum() < 0.5:
        return None  # free text
    keep = g.value_counts().head(25).index
    return g.where(g.isin(keep), "all others")


def breakdown(df: pd.DataFrame, focus: Focus, column: str) -> pd.DataFrame:
    """Focus value and row count per group of a column."""
    g = groups(df, column)
    if g is None:
        return pd.DataFrame(columns=["group", "value", "rows"])
    t = pd.DataFrame({"group": g, "y": focus.values(df)}).dropna(subset=["y"]).groupby("group", observed=True)["y"].agg(["mean", "size"]).reset_index()
    t.columns = ["group", "value", "rows"]
    ordered = isinstance(t["group"].dtype, pd.CategoricalDtype)
    t["group"] = t["group"].astype(str)
    return t if ordered else t.sort_values("value", ascending=False, ignore_index=True)


def _test(df, focus, column):
    g, y = groups(df, column), focus.values(df)
    if g is None:
        return None
    d = pd.DataFrame({"g": g, "y": y}).dropna(subset=["y"])
    size = d.groupby("g", observed=True)["y"].transform("size")
    d = d[size >= 5]
    if d["g"].nunique() < 2 or len(d) < 30 or d["y"].nunique() < 2:
        return None
    if focus.kind == "share":
        tab = pd.crosstab(d["g"].astype(str), d["y"])
        chi, p, dof, _ = stats.chi2_contingency(tab)
        # bias-corrected Cramer's V, so columns with many groups are not flattered
        v = np.sqrt(max(0.0, chi / len(d) - dof / (len(d) - 1)))
        return float(v), float(p), "chi-squared test"
    arrays = [a["y"].to_numpy() for _, a in d.groupby("g", observed=True)]
    h, p = stats.kruskal(*arrays)
    ranks = d["y"].rank()
    means = ranks.groupby(d["g"], observed=True).agg(["mean", "size"])
    eta = (means["size"] * (means["mean"] - ranks.mean()) ** 2).sum() / ((ranks - ranks.mean()) ** 2).sum()
    k = len(arrays)
    eta = max(0.0, 1 - (1 - eta) * (len(d) - 1) / (len(d) - k))
    return float(np.sqrt(eta)), float(p), "Kruskal-Wallis test"


def _where(column: str, group: str) -> str:
    if group == "blank":
        return f"with {column} blank"
    return f"with {column} {group}" if re.match(r"^[\d.,-]+( to |$)", group) else f"with {column} '{group}'"


def _driver(df, focus, column, v, p, test, overall) -> Finding:
    t = breakdown(df, focus, column)
    floor = max(30, 0.01 * len(df))
    big = t[(t["rows"] >= floor) & (t["group"] != "all others")]
    big = big if len(big) >= 2 else t
    far = big.loc[(big["value"] - overall).abs().idxmax()]
    top, low = big.loc[big["value"].idxmax()], big.loc[big["value"].idxmin()]
    detail = (f"By {column}, it runs from {focus.show(low['value'])} ({low['group']}) to {focus.show(top['value'])} ({top['group']}). "
              f"{far['rows']:,.0f} rows are in the group above.")
    return Finding(f"{focus.say(far['value'], _where(column, far['group']))}, against {focus.show(overall)} overall",
                   detail, column, v, p, "driver", t, test)


def _pocket(df, focus, columns) -> Finding | None:
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    y = focus.values(df)
    d = df.loc[y.notna(), columns]
    y = y.dropna()
    if len(d) < 400 or len(columns) < 2:
        return None
    X, meaning = {}, {}
    for c in columns:
        s = d[c]
        if is_number(s):
            X[c] = s.fillna(s.median())
            meaning[c] = (c, None)
        elif is_text(s) or s.nunique() == 2:
            t = s.astype("string").fillna("blank").astype(str)
            for v in t.value_counts().head(8).index:
                k = f"{c}\0{v}"
                X[k], meaning[k] = (t == v).astype(int), (c, v)
    if not X:
        return None
    X = pd.DataFrame(X)
    rng = np.random.default_rng(7)
    half = rng.random(len(X)) < 0.5
    leaf = max(40, int(0.05 * half.sum()))
    Tree = DecisionTreeClassifier if focus.kind == "share" else DecisionTreeRegressor
    tree = Tree(max_depth=3, min_samples_leaf=leaf, random_state=7).fit(X[half], y[half])
    test_leaf = tree.apply(X[~half])
    train = pd.Series(y[half].to_numpy()).groupby(tree.apply(X[half])).mean()
    overall = float(y[~half].mean())
    best = (train - y[half].mean()).abs().idxmax() if focus.kind == "average" else train.idxmax()
    inside = y[~half][test_leaf == best]
    if len(inside) < 30:
        return None
    # walk to the leaf and read off its conditions
    tr, node, path = tree.tree_, 0, []
    target = X[~half][test_leaf == best].iloc[0].to_numpy(dtype=np.float32)
    names = list(X.columns)
    while tr.children_left[node] != -1:
        k, th = names[tr.feature[node]], tr.threshold[node]
        left = target[tr.feature[node]] <= th
        path.append((k, "<=" if left else ">", th))
        node = tr.children_left[node] if left else tr.children_right[node]
    limits: dict[str, dict] = {}
    text = []
    for k, op, th in path:
        c, v = meaning[k]
        if v is None:
            limits.setdefault(c, {})[op] = min(th, limits.get(c, {}).get(op, th)) if op == "<=" else max(th, limits.get(c, {}).get(op, th))
        else:
            shown = "blank" if v == "blank" else f"'{v}'"
            text.append(f"{c} {'is' if op == '>' else 'is not'} {shown}")
    for c, lim in limits.items():
        lo, hi = lim.get(">"), lim.get("<=")
        vals = df[c].dropna()
        lo = vals[vals > lo].min() if lo is not None else None
        hi = vals[vals <= hi].max() if hi is not None else None
        text.append(f"{c} from {num(lo)} to {num(hi)}" if lo is not None and hi is not None else f"{c} up to {num(hi)}" if hi is not None else f"{c} at least {num(lo)}")
    value = float(inside.mean())
    rest = y[~half][test_leaf != best]
    if len(path) < 2 or (focus.kind == "share" and value < overall * 1.2) or len(rest) < 30:
        return None
    p = float(stats.mannwhitneyu(inside, rest).pvalue)
    if p > 0.01:
        return None
    r = abs(float(np.corrcoef((test_leaf == best).astype(float), y[~half])[0, 1]))
    rule = " and ".join(text)
    share = len(inside) / int((~half).sum())
    lead = f"{focus.show(value)} {focus.phrase}" if focus.kind == "share" else f"{focus.column} averages {focus.show(value)}"
    return Finding(f"The group that stands out most: {lead}, against {focus.show(overall)} overall",
                   f"It is {share:.0%} of the data: {rule}. Found on half the rows and measured on the other half.",
                   " + ".join(dict.fromkeys(meaning[k][0] for k, _, _ in path)), r, p, "pocket",
                   pd.DataFrame({"group": ["This group", "Everyone else"], "value": [value, float(rest.mean())], "rows": [len(inside), len(rest)]}), "held-out rows, Mann-Whitney test")


def _same_story(df, found: list[Finding]) -> list[Finding]:
    """If one column fixes another (every city has one development index), report the story once."""
    late = []
    for f in found:
        for g in found:
            if f is g or f in late or g in late or is_number(df[f.column]):
                continue
            if 5 < df[f.column].nunique() < len(df) / 20 and is_number(df[g.column]) and df.groupby(f.column, observed=True)[g.column].nunique().max() == 1:
                g.detail += f" Every {f.column} has a single {g.column}, so {f.column} tells the same story."
                late.append(f)
    return [f for f in found if f not in late] + late


def month_series(df: pd.DataFrame, date: str, focus: Focus | None = None, total: bool = False) -> pd.DataFrame:
    d = pd.DataFrame({"month": df[date].dt.to_period("M").dt.to_timestamp(), "y": focus.values(df) if focus else 1.0}).dropna()
    g = d.groupby("month")["y"]
    t = (g.sum() if total or focus is None else g.mean()).rename("value").to_frame()
    t["rows"] = g.size()
    return t.reset_index()


def date_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().mean() > 0.5]


def _trend(df, focus) -> list[Finding]:
    out = []
    for c in date_columns(df)[:1]:
        for f, name in ((None, "Rows"), (focus, focus.title if focus else "")):
            if f is None and focus is not None and name != "Rows":
                continue
            t = month_series(df, c, f)
            last_day = df[c].max()
            if len(t) and (last_day + pd.Timedelta(days=1)).month == last_day.month and last_day.day < 26:
                t = t.iloc[:-1]  # unfinished month
            t = t[t["rows"] >= 10] if f else t
            if len(t) < 5:
                continue
            last, prior = t.iloc[-1], t.iloc[:-1]["value"].tail(12)
            spread = max(1.4826 * float((prior - prior.median()).abs().median()), 1e-9)
            z = (last["value"] - prior.median()) / spread
            change = last["value"] / prior.median() - 1 if prior.median() else 0
            if abs(z) < 3 or abs(change) < 0.08:
                continue
            show = f.show if f else (lambda v: f"{v:,.0f}")
            what = f.title if f else "Number of rows"
            out.append(Finding(f"{what} {'jumped' if change > 0 else 'dropped'} to {show(last['value'])} in {last['month']:%B %Y}, from a usual {show(prior.median())}",
                               f"That is {abs(change):.0%} {'above' if change > 0 else 'below'} the middle of the previous {len(prior)} months and well outside their normal movement.",
                               c, min(1.0, abs(change)), 0.0, "trend", t[["month", "value", "rows"]], "distance from the median month"))
    return out


def _pairs(df, focus) -> list[Finding]:
    num = [c for c in df.columns if is_number(df[c]) and df[c].nunique() > 8 and not is_id(df[c], c) and not (focus and c == focus.column)][:20]
    out = []
    if len(num) > 1:
        r = df[num].corr(method="spearman")
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                v = r.loc[a, b]
                if abs(v) >= 0.6:
                    out.append(Finding(f"{a} and {b} move together" if v > 0 else f"{a} goes down as {b} goes up",
                                       f"Rank correlation {v:.2f}. " + ("They may be measuring nearly the same thing, so avoid using both in one model." if abs(v) > 0.9 else "One may explain part of what the other seems to show."),
                                       f"{a} + {b}", abs(float(v)), 0.0, "pair", test="Spearman correlation"))
    return sorted(out, key=lambda f: -f.strength)[:2]


@dataclass
class Analysis:
    focus: Focus | None
    overall: float
    findings: list[Finding]
    no_effect: list[str]
    skipped: list[str]
    same: list[str] = field(default_factory=list)  # another way of writing the focus itself


def analyse(df: pd.DataFrame, focus: Focus | None) -> Analysis:
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=7)
    found: list[Finding] = []
    none, skipped, same, overall = [], [], [], float("nan")
    if focus:
        overall = float(focus.values(df).mean())
        tests = {}
        for c in df.columns:
            if c == focus.column:
                continue
            r = _test(df, focus, c)
            if r is None:
                skipped.append(c)
            elif r[0] >= 0.97:
                same.append(c)
            else:
                tests[c] = r
        ps = pd.Series({c: r[1] for c, r in tests.items()}, dtype=float)
        if len(ps):
            ps = pd.Series(stats.false_discovery_control(ps.to_numpy()), index=ps.index)
        for c, (v, _, test) in tests.items():
            if ps[c] < 0.01 and v >= 0.05:
                found.append(_driver(df, focus, c, v, float(ps[c]), test, overall))
            else:
                none.append(c)
        found.sort(key=lambda f: -f.strength)
        strong = [f.column for f in found if not re.search(SENSITIVE, snake(f.column))][:6]
        found = _same_story(df, found)
        pocket = _pocket(df, focus, strong)
        if pocket:
            found.insert(1 if found else 0, pocket)
    trends = _trend(df, focus)
    found = trends + found if any(t.strength > 0.15 for t in trends) else found + trends
    return Analysis(focus, overall, found + _pairs(df, focus), none, skipped, same)
