"""
Find what is wrong with a table and propose fixes the analyst can accept or reject.

Every fix is a short piece of pandas code. The app runs exactly that code, and the
same code goes into the exported script and notebook, so what you approve on screen
is what you hand over.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PLACEHOLDERS = {"", "-", "--", "?", "n/a", "na", "nan", "none", "null", "nil", "missing", "not available", "tbd", "#n/a", "#ref!", "#value!"}
OK_BLANK = 0.005  # numeric columns with fewer blanks than this are usable as they are


@dataclass
class Fix:
    id: str
    title: str
    why: str
    column: str | None
    rows: int
    code: str
    default: bool = True
    blocking: bool = True  # the column is not analysis-ready until this is dealt with
    enabled: bool = True
    examples: list[tuple[str, str]] = field(default_factory=list)


def is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)


def is_number(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def snake(name: str) -> str:
    n = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).strip())
    n = re.sub(r"[^0-9a-zA-Z]+", "_", n).strip("_").lower() or "column"
    return f"c_{n}" if n[0].isdigit() else n


def is_id(s: pd.Series, name: str) -> bool:
    """An identifier: unique per row and either named like one or made of long codes."""
    n = len(s)
    if n < 20 or s.nunique() < 0.98 * n:
        return False
    named = re.search(r"(^|_)(id|uuid|key|code|no|number|index)$", snake(name)) is not None
    return named or is_text(s)


def run_code(df: pd.DataFrame, code: str) -> pd.DataFrame:
    """Run one of our own generated snippets. Column names and values only ever enter it through repr()."""
    env = {"df": df.copy(), "pd": pd, "np": np}
    exec(code, env)  # noqa: S102
    return env["df"]


# ---------------- detectors: each yields fixes for the table as it stands at that step ----------------
def _names(df):
    new, used = {}, set()
    for c in df.columns:
        base = n = snake(c)
        k = 2
        while n in used:
            n, k = f"{base}_{k}", k + 1
        used.add(n)
        if n != c:
            new[c] = n
    if new:
        ex = ", ".join(f"'{a}' becomes '{b}'" for a, b in list(new.items())[:2])
        yield Fix("names", "Make column names consistent", f"{len(new)} names have spaces, capitals or symbols that are awkward in code and SQL. For example, {ex}.",
                  None, 0, f"df = df.rename(columns={new!r})", blocking=False)


def _empty(df):
    empty = [c for c in df.columns if df[c].isna().all()]
    if empty:
        yield Fix("empty_columns", f"Drop {len(empty)} empty column{'s' * (len(empty) > 1)}", f"{', '.join(empty)}: no values at all.", empty[0], len(df),
                  f"df = df.drop(columns={empty!r})")
    rows = int(df.isna().all(axis=1).sum())
    if rows:
        yield Fix("empty_rows", f"Drop {rows:,} empty rows", "Every cell in these rows is blank.", None, rows, "df = df.dropna(how='all').reset_index(drop=True)")


def _spaces(df):
    for c in df.columns:
        if is_text(df[c]):
            s = df[c].dropna().astype(str)
            n = int((s != s.str.strip().str.replace(r"\s+", " ", regex=True)).sum())
            if n:
                yield Fix(f"spaces:{c}", f"Trim stray spaces in {c}", "'Pune' and 'Pune ' would be counted as two different values.", c, n,
                          f"df[{c!r}] = df[{c!r}].str.strip().str.replace(r'\\s+', ' ', regex=True)")


def _placeholders(df):
    for c in df.columns:
        if is_text(df[c]):
            s = df[c].dropna().astype(str)
            hit = s[s.str.strip().str.lower().isin(PLACEHOLDERS)]
            if len(hit):
                vals = sorted(hit.unique().tolist())
                yield Fix(f"placeholder:{c}", f"Turn placeholders into real blanks in {c}", f"{', '.join(repr(v) for v in vals[:4])} stands for 'no value' but would be counted as a category.",
                          c, len(hit), f"df[{c!r}] = df[{c!r}].replace({vals!r}, np.nan)")


def _spelling(df):
    for c in df.columns:
        if not is_text(df[c]):
            continue
        counts = df[c].dropna().astype(str).value_counts()
        if not 1 < len(counts) <= 2000 or len(counts) > 0.5 * len(df):
            continue
        groups: dict[str, list[str]] = {}
        for v in counts.index:  # most common spelling first
            groups.setdefault(re.sub(r"[\s_\-.]+", " ", v).strip().lower(), []).append(v)
        m = {v: g[0] for g in groups.values() for v in g[1:] if v.strip()}
        if m:
            a, b = next(iter(m.items()))
            yield Fix(f"spelling:{c}", f"Merge {len(m)} duplicate spelling{'s' * (len(m) > 1)} in {c}", f"'{a}' and '{b}' are the same thing written differently. I keep the most common spelling.",
                      c, int(counts[list(m)].sum()), f"df[{c!r}] = df[{c!r}].replace({m!r})")
        # ranges such as 10-49 where some were typed (or auto-corrected) with a slash
        ranged = [v for v in counts.index if re.fullmatch(r"\d+\s*-\s*\d+", v)]
        slashed = {v: v.replace("/", "-") for v in counts.index if re.fullmatch(r"\d+/\d+", v)}
        if len(ranged) >= 2 and slashed and len(slashed) < len(ranged):
            a, b = next(iter(slashed.items()))
            yield Fix(f"range:{c}", f"Repair the range '{a}' in {c}", f"The other sizes use a hyphen ({ranged[0]}, {ranged[1]}), so '{a}' should be '{b}'. It would sort and read wrongly in every chart.",
                      c, int(counts[list(slashed)].sum()), f"df[{c!r}] = df[{c!r}].replace({slashed!r})")


_NUM = r"[-+(]?\s*[$€£₹]?\s*-?[\d,]*\.?\d+\s*%?\)?"


def _types(df):
    for c in df.columns:
        if not is_text(df[c]):
            continue
        s = df[c].dropna().astype(str).str.strip()
        if s.empty or s.nunique() < 3 or s.str.fullmatch(r"0\d+").mean() > 0.05:  # leading zeros: codes, not numbers
            continue
        bounds = {v: (float(v[1:]) + 1 if v[0] == ">" else float(v[1:]) - 1) for v in s.unique() if re.fullmatch(r"[<>]\d+(\.\d+)?", v)}
        plain = s.str.fullmatch(_NUM)
        if (plain | s.isin(bounds)).mean() >= 0.95 and plain.any():
            if bounds:
                show = " and ".join(f"'{k}' becomes {v:g}" for k, v in sorted(bounds.items()))
                yield Fix(f"number:{c}", f"Turn {c} into a number", f"It is stored as text because of open-ended values. {show}, so you can average it, sort it and chart it.",
                          c, len(s), f"df[{c!r}] = pd.to_numeric(df[{c!r}].replace({ {k: f'{v:g}' for k, v in bounds.items()}!r}), errors='coerce')")
            else:
                bad = int((~plain).sum())
                yield Fix(f"number:{c}", f"Turn {c} into a number", "It is stored as text, so it cannot be summed or averaged." + (f" {bad:,} values that are not numbers become blank." if bad else ""),
                          c, len(s), f"df[{c!r}] = pd.to_numeric(df[{c!r}].astype('string').str.replace(r'[^0-9.()\\-]', '', regex=True)"
                                     f".str.replace(r'^\\((.*)\\)$', r'-\\1', regex=True), errors='coerce').astype('float64')")
            continue
        if s.str.contains(r"\d").mean() > 0.95 and s.str.contains(r"[-/:]|[A-Za-z]{3}").mean() > 0.95:
            dates = pd.to_datetime(s, errors="coerce", format="mixed")
            if dates.notna().mean() >= 0.95 and dates.dt.year.between(1900, 2100).mean() >= 0.95:
                day_first = False
                parts = s.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}")
                if parts.notna().all(axis=1).mean() > 0.9:
                    day_first = parts[0].astype(float).max() > 12
                yield Fix(f"date:{c}", f"Turn {c} into a date", "It is stored as text, so trends and date filters would not work." + (" Read as day first." if day_first else ""),
                          c, len(s), f"df[{c!r}] = pd.to_datetime(df[{c!r}], errors='coerce', format='mixed', dayfirst={day_first})")


def _duplicates(df):
    n = int(df.duplicated().sum())
    if n:
        yield Fix("duplicates", f"Remove {n:,} duplicate rows", "They are identical in every column, so they would be counted twice.", None, n, "df = df.drop_duplicates().reset_index(drop=True)")


def _constant(df):
    c1 = [c for c in df.columns if df[c].nunique(dropna=False) == 1 and len(df) > 1]
    if c1:
        yield Fix("constant", f"Drop {len(c1)} column{'s' * (len(c1) > 1)} with one value", f"{', '.join(c1)}: the same in every row, so nothing to compare.", c1[0], len(df),
                  f"df = df.drop(columns={c1!r})")


def _blanks(df):
    for c in df.columns:
        s = df[c]
        n = int(s.isna().sum())
        if not n:
            continue
        share = n / len(s)
        pct = f"{share:.0%}" if share >= 0.01 else "Under 1%"
        if is_text(s) and not is_id(s.dropna(), c):
            yield Fix(f"blank:{c}", f"Label the blanks in {c}", f"{pct} of rows are blank. I label them 'Unknown' and do not guess a value, because a blank often means something.",
                      c, n, f"df[{c!r}] = df[{c!r}].fillna('Unknown')")
        elif is_number(s) and s.notna().any():
            med = float(s.median())
            med = int(med) if med.is_integer() else med
            yield Fix(f"blank:{c}", f"Fill the blanks in {c} with the median ({med:g})", f"{pct} of rows are blank. Off by default: filling pulls values to the middle, and averages already skip blanks.",
                      c, n, f"df[{c!r}] = df[{c!r}].fillna({med!r})", default=False, blocking=share > OK_BLANK)


def _typos(df):
    for c in df.columns:
        s = df[c]
        if not is_number(s) or s.nunique() < 50 or is_id(s, c) or s.min() < 0:
            continue
        edge = float(s.quantile(0.995))
        far = s > 5 * edge
        n = int(far.sum())
        # a slipped decimal stands apart; a long tail of real values does not leave a gap
        if edge > 0 and 0 < n <= max(1, 0.002 * len(s)) and s[far].min() > 2 * s[~far].max():
            yield Fix(f"typo:{c}", f"Blank out {n} impossible-looking value{'s' * (n > 1)} in {c}",
                      f"The largest is {s.max():,.0f}, while 99.5% of values are under {edge:,.0f}. That looks like a slipped decimal point, and a few of these can wreck an average.",
                      c, n, f"df[{c!r}] = df[{c!r}].mask(df[{c!r}] > {5 * edge!r})")


def _outliers(df):
    for c in df.columns:
        s = df[c]
        if not is_number(s) or s.nunique() < 20 or is_id(s, c):
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        w = q3 - q1
        if w <= 0:
            continue
        lo, hi = float(q1 - 3 * w), float(q3 + 3 * w)
        n = int(((s < lo) | (s > hi)).sum())
        if n:
            where = f"above {hi:,.4g}" if s.min() >= lo else (f"below {lo:,.4g}" if s.max() <= hi else f"outside {lo:,.4g} to {hi:,.4g}")
            yield Fix(f"outliers:{c}", f"Cap {n:,} extreme values in {c}", f"They are {where}. Off by default: extreme is not the same as wrong, so check a few first.",
                      c, n, f"df[{c!r}] = df[{c!r}].clip({lo!r}, {hi!r})", default=False, blocking=False)


STEPS = [_names, _empty, _spaces, _placeholders, _spelling, _types, _duplicates, _constant, _typos, _blanks, _outliers]


def _examples(before: pd.DataFrame, f: Fix, n: int = 6) -> list[tuple[str, str]]:
    """A few distinct values as they were and as the fix leaves them."""
    if f.column is None or f.column not in before:
        return []
    try:
        after = run_code(before, f.code)
    except Exception:  # noqa: BLE001 - an example is optional, the fix itself is run separately
        return []
    if f.column not in after or len(after) != len(before):
        return []
    show = lambda v: "(blank)" if pd.isna(v) else f"{v:%d %b %Y}" if hasattr(v, "strftime") else f"{v:g}" if isinstance(v, float) else str(v).replace(" ", "·") if str(v) != str(v).strip() else str(v)  # noqa: E731
    pairs = pd.DataFrame({"a": before[f.column].map(show, na_action=None), "b": after[f.column].map(show, na_action=None)})
    return list(pairs[pairs["a"] != pairs["b"]].drop_duplicates().head(n).itertuples(index=False, name=None))


def review(df: pd.DataFrame, choices: dict[str, bool] | None = None) -> tuple[list[Fix], pd.DataFrame]:
    """
    Walk the steps in order. Each step looks at the table left by the fixes accepted so
    far, so rejecting an early fix correctly changes what the later steps propose.
    Returns every proposed fix and the cleaned table.
    """
    choices = choices or {}
    fixes, work = [], df
    for step in STEPS:
        found = list(step(work))
        for f in found:
            f.enabled = choices.get(f.id, f.default)
            f.examples = _examples(work, f)
            if f.enabled:
                work = run_code(work, f.code)
        fixes += found
    return fixes, work


def column_status(raw: pd.DataFrame, fixes: list[Fix]) -> list[dict]:
    """One entry per original column: is it ready to analyse now, and was it ready to begin with?"""
    renames = {}
    for f in fixes:
        if f.id == "names" and f.enabled:
            renames = {c: snake(c) for c in raw.columns}
    out = []
    for c in raw.columns:
        mine = [f for f in fixes if f.blocking and f.column in (c, renames.get(c, c))]
        out.append({"column": c, "filled": float(raw[c].notna().mean()), "problems": len(mine),
                    "ready_before": not mine, "ready": all(f.enabled for f in mine)})
    return out


def loader(filename: str, sniff: bool = False) -> str:
    """The line that loads the original file again, the same way the app did."""
    low = filename.lower()
    if low.endswith((".xlsx", ".xls")):
        return f"df = pd.read_excel({filename!r})"
    if low.endswith(".parquet"):
        return f"df = pd.read_parquet({filename!r})"
    return f"df = pd.read_csv({filename!r}, sep=None, engine='python')" if sniff else f"df = pd.read_csv({filename!r})"


def script(fixes: list[Fix], filename: str, sniff: bool = False, prep: str = "") -> str:
    """The accepted fixes as a plain Python script."""
    on = [f for f in fixes if f.enabled]
    body = "\n\n".join(f"# {f.title}\n{f.code}" for f in on) or "# No fixes were needed."
    prep = f"{prep}\n" if prep else ""
    return f"import numpy as np\nimport pandas as pd\n\n{loader(filename, sniff)}\n{prep}\n{body}\n\ndf.to_csv({'cleaned_' + filename.rsplit('.', 1)[0] + '.csv'!r}, index=False)\n"
