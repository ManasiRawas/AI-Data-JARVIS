"""
ADA, the Analyst's Data Assistant: a data analyst's assistant.

Load a table and it checks it, cleans it, finds what matters, answers questions,
tests whether an outcome can be predicted and hands over the work as files.

    streamlit run app.py
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ada import handover, ui
from ada.ask_local import read
from ada.cleaning import column_status, is_id, is_number, review, script
from ada.command import command
from ada.compare import compare
from ada.datastore import DataStore, clean_name
from ada.documents import DocIndex
from ada.dropzone import zone
from ada.drivers import explain, from_question
from ada.findings import analyse, breakdown, date_columns, focus_for, focus_options, groups, guess_focus, month_series, num
from ada.llm import GeminiLLM, LLMUnavailable
from ada.memory import is_follow_up, points_back
from ada.metrics import MetricStore, month, quarter
from ada.orchestrator import answer
from ada.predict import train
from ada.report import chart_for

ROOT = Path(__file__).parent
MAX_QUESTIONS = 30
GH = "https://github.com/ManasiRawas/AI-Data-JARVIS"

SAMPLES = {
    "Data scientists changing jobs (HR)": {
        "file": "hr_job_change.csv", "title": "Who is looking to change jobs", "call": "the HR data", "focus": "target", "phrase": "are looking to change jobs", "noun": "people",
        "source": "Data: HR Analytics, Job Change of Data Scientists (Kaggle, public domain).",
        "aliases": {"looking to change jobs": "target", "change jobs": "target", "job change": "target", "changing jobs": "target", "new job": "target", "looking": "target", "leave": "target", "leaving": "target"},
        "ask": ["Which company size has the highest share looking to change jobs?", "Average training hours by education level", "How many people have more than 10 years experience?", "What drives people to change jobs?"]},
    "Online orders, straight from a messy export": {
        "file": "online_orders_messy.csv", "title": "Which orders come back", "call": "the orders export", "focus": "returned", "phrase": "are returned", "noun": "orders",
        "source": "Data: invented for this project, with typical export problems built in.",
        "aliases": {"return": "returned", "return rate": "returned", "rating": "customer_rating", "spend": "order_value", "sale": "order_value", "revenue": "order_value", "payment": "payment_mode"},
        "ask": ["Return rate by category", "Total order value by month in 2026", "Average delivery days in Jaipur", "What drives returns?"]},
}
COMPANY = "Nimbus, a software company (3 tables and 6 PDFs)"
OWN = "My own file"

st.set_page_config(page_title="ADA, the Analyst's Data Assistant", page_icon="◎", layout="wide")
try:  # Streamlit Cloud secrets -> environment
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODELS", "GEMINI_EMBED_MODEL"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
except Exception:  # noqa: BLE001 - no secrets file locally
    pass
st.markdown(ui.CSS, unsafe_allow_html=True)
ui.sky()
ss = st.session_state


# ---------------- resources ----------------
@st.cache_data(show_spinner=False)
def sample(file: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "samples" / file)


@st.cache_resource(show_spinner=False)
def company_tables() -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted((ROOT / "data" / "demo").glob("*.csv"))}


@st.cache_resource(show_spinner=False)
def company_store() -> DataStore:
    s = DataStore()
    for n, d in company_tables().items():
        s.add(n, d)
    return s


@st.cache_resource(show_spinner="Reading the company's documents")
def company_index(use_ai: bool) -> DocIndex:
    return DocIndex.from_files([(p.name, p.read_bytes()) for p in sorted((ROOT / "docs" / "demo").glob("*.pdf"))], get_llm() if use_ai else None)


@st.cache_resource(show_spinner=False)
def company_metrics() -> MetricStore:
    return MetricStore.load(ROOT / "data" / "demo" / "metrics.yaml")


@st.cache_resource(show_spinner=False)
def answer_cache() -> dict:
    return {}


@st.cache_data(show_spinner="Checking every column", max_entries=8)
def cached_review(key: str, choices: tuple, _raw: pd.DataFrame):
    return review(_raw, dict(choices))


@st.cache_data(show_spinner="Looking for what matters", max_entries=16)
def cached_analysis(key: str, choices: tuple, focus: str | None, _df: pd.DataFrame, _focus):
    return analyse(_df, _focus)


@st.cache_resource(show_spinner="Training on three quarters of the rows, testing on the rest", max_entries=6)
def cached_model(key: str, choices: tuple, focus: str, sensitive: bool, leave_out: tuple, _df: pd.DataFrame, _focus):
    return train(_df, _focus, sensitive, leave_out)


def get_llm():
    if "llm" not in ss:
        try:
            ss.llm = GeminiLLM()
        except LLMUnavailable:
            ss.llm = None
    return ss.llm


def page_in_page(page: str, height: int):
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:
        st.components.v1.html(page, height=height, scrolling=True)


def ease_memory(limit_mb: int = 1700):
    """The free server has about 2.7 GB for everyone. Long before that is full, let go of everything that can be worked out again."""
    try:
        used = int(re.search(r"VmRSS:\s+(\d+)", Path("/proc/self/status").read_text())[1]) / 1024
    except (OSError, TypeError):
        return
    if used > limit_mb:
        for f in (cached_review, cached_analysis, workbook_bytes, cached_model, active_store):
            f.clear()
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass


def tell(text: str):
    """Something typed in the bar or said out loud: a command opens the right screen, anything else is a question."""
    c = command(text, VIEWS, df)
    if not c:
        ss.pending, ss.go = text, "Ask"
        return
    ss.go = c["view"]
    if c.get("column"):
        ss[f"set_by:{key}"] = c["column"]
    if c.get("by"):
        line_up(c["by"], c["a"], c["b"])


def line_up(by: str, a: str, b: str):
    """Set the Compare screen to these two groups."""
    ss[f"cmp:{key}"], ss[f"cmp_by:{key}"], ss[f"cmp_a:{key}:{by}"], ss[f"cmp_b:{key}:{by}:{a}"] = "Two groups", by, a, b


def heard(event):
    """Act once on something the person did with ADA's core: clicked a column, or asked out loud."""
    if not event or event.get("id", 0) <= ss.get("core_event", 0):
        return
    ss.core_event = event["id"]
    if event["do"] == "ask" and event.get("text"):
        tell(event["text"])
        ss.aloud = True
        st.rerun()
    if event["do"] == "column":
        c = event["column"]
        if c in options:
            ss[f"set_focus:{key}"] = c
        else:
            ss.go, ss[f"set_by:{key}"] = "Explore", c
        st.rerun()


def go_to(view: str, question: str | None = None):
    ss.view = view
    if question:
        ss.pending = question


llm = get_llm()
ss.setdefault("asked", 0)
ss.setdefault("choices", {})
ss.setdefault("chats", {})

# ---------------- header: what are we looking at ----------------
h1, h2 = st.columns([1, 1.25], vertical_alignment="bottom")
h1.markdown('<div class="mark">ADA<small>The Analyst\'s Data Assistant</small></div>', unsafe_allow_html=True)
source = h2.selectbox("Data", [*SAMPLES, COMPANY, OWN], key="source")
info: dict = SAMPLES.get(source, {})
index, metrics, docs_sig = DocIndex([]), MetricStore(), ""

if source == COMPANY:
    tables = company_tables()
    index, metrics = company_index(llm is not None), company_metrics()
    info = {"source": "Data: a fictional company invented for this project.", "aliases": {}, "ask": [
        "Which region had the highest churn in Q3 2026?", "Why did churn rise in Q3 2026, and does the data back up the board report?",
        "What is the refund policy?", "Is APAC support meeting the resolution targets in the handbook?"]}
elif source == OWN:
    mine = ss.setdefault("mine", {})  # name -> {"loaded": Loaded, "doc": bytes}
    if not mine or ss.get("adding"):
        try:
            got = zone(f"drop:{ss.setdefault('drops', 0)}")
        except Exception as e:  # noqa: BLE001
            got, ss.drop_errors = [], [f"I could not read that: {e}"]
            ss.drops += 1
        if got:
            errors = []
            for f in got:
                try:
                    with st.spinner(f"Reading {f.name}"):
                        t = f.table() if f.is_table else None
                    if t is not None and (t.df.empty or not t.df.shape[1]):
                        errors.append(f"{f.name} has no rows.")
                        continue
                    mine[f.name] = {"loaded": t, "doc": None if f.is_table else f.data}
                except Exception as e:  # noqa: BLE001
                    errors.append(f"I could not read {f.name}: {e}")
            ss.drops += 1            # a fresh drop zone, so the browser and the server both let go of the file
            ss.adding, ss.drop_errors = False, errors
            st.rerun()
        st.caption("CSV files can be any size. A big one is read inside your browser, which counts every row and sends ADA a random sample, so the page stays fast. "
                   "Excel up to 15 MB, Parquet up to 100 MB, PDF, Word and text documents too. Files stay in this session and are not kept. "
                   "Questions answered by AI send column names, sample values and results to Google Gemini.")
    for e in ss.get("drop_errors", []):
        st.error(e)
    if mine:
        with st.container(horizontal=True):
            for n in list(mine):
                if st.button(f"{n}  ✕", key=f"rm:{n}", help="Remove this file"):
                    mine.pop(n)
                    st.rerun()
            if not ss.get("adding") and st.button("Add a file", icon=":material/add:"):
                ss.adding, ss.drop_errors = True, []
                st.rerun()
    tables, docs = {}, []
    for n, f in mine.items():
        if f["loaded"] is None:
            docs.append((n, f["doc"]))
            continue
        d, total, stem = f["loaded"].df, f["loaded"].total, Path(n).stem
        if f["loaded"].sampled:
            st.markdown(f'<p class="note" style="max-width:none;margin:0">{ui.html.escape(n)} has <b>{total:,}</b> rows. I\'m working on <b>{len(d):,}</b> of them, picked at random. Averages and shares hold for the whole file; '
                        f'multiply counts and totals by {total / len(d):,.1f}.</p>', unsafe_allow_html=True)
        tables[stem], ss[f"whole:{stem}"], ss[f"name:{stem}"] = d, total, n
    if docs:
        docs_sig = "docs:" + hashlib.md5(b"".join(b for _, b in docs)).hexdigest()  # noqa: S324
        if docs_sig not in ss:
            with st.spinner("Reading your documents"):
                ss[docs_sig] = DocIndex.from_files(docs, llm)
        index = ss[docs_sig]
    if not tables:
        st.markdown('<p class="say">Give me a table and I will check it, clean it, tell you what stands out and answer questions about it. '
                    'No table to hand? Pick one of the examples above.</p>', unsafe_allow_html=True)
        st.stop()
else:
    tables = {Path(info["file"]).stem: sample(info["file"])}

if len(tables) > 1:
    active = st.segmented_control("Table", list(tables), default=next(iter(tables)), key=f"table:{source}", format_func=ui.pretty) or next(iter(tables))
else:
    active = next(iter(tables))
raw = tables[active].reset_index(drop=True)
if source == COMPANY:
    info["noun"] = {"customers": "customers", "invoices": "invoices", "support_tickets": "tickets"}[active]
    if active == "customers":
        info |= {"focus": "status", "phrase": "have churned"}
key = f"{source}|{active}|{len(raw)}|{hash(tuple(raw.columns))}|{int(pd.util.hash_pandas_object(raw.head(2000).astype(str)).sum())}"
noun = info.get("noun", "rows")

# ---------------- the work every view shares ----------------
choices = tuple(sorted(ss.choices.get(key, {}).items()))
fixes, df = cached_review(key, choices, raw)
status = column_status(raw, fixes)
options = focus_options(df)
default_focus = info.get("focus") if info.get("focus") in options else guess_focus(df)
if ss.get(f"set_focus:{key}") in options:
    ss[f"focus:{key}"] = ss.pop(f"set_focus:{key}")
if ss.get(f"focus:{key}") not in options:
    ss.pop(f"focus:{key}", None)
focus_col = ss.get(f"focus:{key}", default_focus)
focus = focus_for(df, focus_col, info.get("phrase", "") if focus_col == info.get("focus") else "", noun) if focus_col else None
if focus is None and options:
    focus = focus_for(df, options[0], noun=noun)
an = cached_analysis(key, choices, focus.column if focus else None, df, focus)
show = focus.show if focus else (lambda v: f"{v:,.0f}")

VIEWS = ["Briefing", "Clean", "Explore", "Compare", "Ask", "Predict", *(["Root cause"] if metrics else []), "Hand over", "Under the hood"]
if ss.get("go") in VIEWS:  # asked for by ADA's core
    ss.view = ss.pop("go")
if ss.get("view") not in VIEWS:  # first visit, or the view does not exist for this data
    ss.view = ss.get("last_view") if ss.get("last_view") in VIEWS else "Briefing"
ss.view = ss.view  # sent on every run, so the lit button always matches the screen
view = st.segmented_control("View", VIEWS, key="view", label_visibility="collapsed") or ss.get("last_view", "Briefing")
ss.last_view = view
table_name = clean_name(active)
fixed = [f for f in fixes if f.enabled]


def lit_group(f) -> str | None:
    """The group a finding's headline is about."""
    if "group" not in f.table or not focus:
        return None
    if f.kind == "pocket":
        return "This group"
    t = f.table[(f.table["rows"] >= max(30, 0.01 * len(df))) & (f.table["group"] != "all others")]
    t = t if len(t) >= 2 else f.table
    return str(t.loc[(t["value"] - an.overall).abs().idxmax(), "group"])


def open_up(column: str):
    ss.view, ss[f"set_by:{key}"] = "Explore", column


def versus(column: str, group: str):
    ss.view = "Compare"
    line_up(column, group, "Everyone else")


# ---------------- briefing ----------------
def briefing():
    n_ready, n_before = sum(s["ready"] for s in status), sum(s["ready_before"] for s in status)
    unit = "rows" if noun == "rows" else noun
    whole = ss.get(f"whole:{active}", 0) if source == OWN else 0
    head = f"I have read {info.get('call', ui.pretty(active))}: {max(whole, len(raw)):,} rows and {raw.shape[1]} columns." + (f" I am working on a random {len(raw):,} of them." if whole > len(raw) else "")
    state = (f"{n_before} of the {len(status)} columns were ready to use." if n_before < len(status) else "Every column was ready to use.")
    if fixed:
        state += f" I made {len(fixed)} fix{'es' * (len(fixed) > 1)}, and you can undo {'any of them' if len(fixed) > 1 else 'it'}."
    if n_ready < len(status):
        state += f" {len(status) - n_ready} still need{'s' if len(status) - n_ready == 1 else ''} your decision."
    top = [f for f in an.findings if f.kind != "pair"][:3]
    if focus:
        about = f"{focus.show(an.overall)} of {unit} {focus.phrase}." if focus.kind == "share" else f"{ui.pretty(focus.column)} averages {focus.show(an.overall)}."
        about += (" Here is the one difference worth knowing." if len(top) == 1 else f" Here are the {len(top)} biggest differences I found.") if top else " Nothing else in the table goes with a meaningful difference in it."
    else:
        about = "I found no yes/no or number column to study, so this briefing covers the condition of the data."
    speech = ui.pretty(" ".join([head, state, about, *[f"{w}. {f.title}." for w, f in zip(("First", "Second", "Third"), top)]]))

    c1, c2 = st.columns([1.12, 1.2], gap="large", vertical_alignment="center")
    with c1:
        event = ui.core(status, speech, size=410 if source == OWN else 480, key=f"core:{key}")
    with c2:
        bold = lambda t: re.sub(r"(?<![\w.])(\d[\d,.]*\d%?|\d%?)(?![\w])", r"<b>\1</b>", t)  # noqa: E731
        with st.container(key="term"):
            st.markdown(f'<p class="say">{bold(ui.pretty(head))}</p><p class="say">{bold(state)}</p><p class="say">{bold(ui.pretty(about))}</p>', unsafe_allow_html=True)
        if options:
            st.selectbox("What do you want to understand?", options, index=options.index(focus.column), key=f"focus:{key}",
                         format_func=lambda c: ui.pretty(f"{c}: {info['phrase'].removeprefix('are ').removeprefix('have ')}" if c == info.get("focus") and info["phrase"].split()[-1] != c else c),
                         help="Everything ADA finds, charts and predicts is about this column.")
        b1, b2 = st.columns(2)
        b1.button(f"Review the {len(fixed)} fix{'es' * (len(fixed) > 1)}" if fixed else "Check the data", on_click=go_to, args=("Clean",), width="stretch")
        b2.button("Ask a question", on_click=go_to, args=("Ask",), width="stretch")
    heard(event)
    if top:
        for i, f in enumerate(top, 1):
            with st.container(key=f"find_{i}"):
                st.markdown(ui.finding(i, f, show if f.kind != "trend" or "Number of rows" not in f.title else (lambda v: f"{v:,.0f}"), lit_group(f)), unsafe_allow_html=True)
                if f.kind == "driver" and f.column in df.columns:
                    with st.container(horizontal=True):
                        st.button(f"Open up {ui.pretty(f.column)}", key=f"open_{i}", on_click=open_up, args=(f.column,), icon=":material/bar_chart:")
                        g = lit_group(f)
                        if g and not is_number(df[f.column]) and 2 <= df[f.column].nunique() <= 60 and g in set(df[f.column].dropna().astype(str)):
                            st.button(f"{g} against everyone else", key=f"versus_{i}", on_click=versus, args=(f.column, g), icon=":material/compare_arrows:")
    rest = [f for f in an.findings if f not in top]
    if rest:
        with st.expander(f"{len(rest)} more finding{'s' * (len(rest) > 1)}"):
            st.markdown("".join(ui.finding(i, f, show, lit_group(f)) for i, f in enumerate(rest, len(top) + 1)), unsafe_allow_html=True)
    if focus and an.same:
        st.markdown(f'<p class="note"><b>Set aside:</b> {ui.pretty(", ".join(an.same))}. It is another way of writing {ui.pretty(focus.column)}, so it explains nothing.</p>', unsafe_allow_html=True)
    if focus and an.no_effect:
        st.markdown(f'<p class="note"><b>Safe to ignore:</b> {ui.pretty(", ".join(an.no_effect))}. The differences are too small to matter or could be chance.</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="note">These are differences between groups, not proof of cause. {info.get("source", "")}</p>', unsafe_allow_html=True)


# ---------------- clean ----------------
def clean_view():
    n_before, n_ready = sum(s["ready_before"] for s in status), sum(s["ready"] for s in status)
    st.header("Clean")
    c = st.columns(4)
    c[0].metric("Columns ready", f"{n_ready} of {len(status)}", f"{n_ready - n_before} fixed" if n_ready > n_before else None)
    c[1].metric("Rows", f"{len(df):,}", f"{len(df) - len(raw):,}" if len(df) != len(raw) else None, delta_color="off")
    c[2].metric("Blank cells", f"{int(df.isna().sum().sum()):,}", f"{int(df.isna().sum().sum() - raw.isna().sum().sum()):,}", delta_color="inverse")
    c[3].metric("Fixes accepted", f"{len(fixed)} of {len(fixes)}")
    if not fixes:
        st.success("I found nothing to fix in this table.")
    else:
        st.markdown('<p class="note">Switch off anything you disagree with. Everything that follows (findings, answers, predictions, files) uses the version you approve.</p>', unsafe_allow_html=True)
        b = st.columns([1, 1, 3])
        if b[0].button("Use my recommendations", width="stretch"):
            set_choices({})
        if b[1].button("Undo everything", width="stretch"):
            set_choices({f.id: False for f in fixes})
        for f in fixes:
            with st.container(border=True):
                a, m = st.columns([5, 1], vertical_alignment="center")
                on = a.toggle(ui.safe(ui.pretty(f.title)), value=f.enabled, key=f"fix:{key}:{f.id}:{f.enabled}")
                a.caption(ui.safe(f"{f.why}" + (f" Affects {f.rows:,} rows." if f.rows else "")))
                with m.popover("Show me", width="stretch"):
                    if f.examples:
                        st.dataframe(pd.DataFrame(f.examples, columns=["Before", "After"]), hide_index=True, width="stretch")
                    st.code(f.code, language="python", wrap_lines=True)
                if on != f.enabled:
                    set_choices({**ss.choices.get(key, {}), f.id: on})
    st.subheader("Your table now")
    st.dataframe(df.head(200), hide_index=True, width="stretch", height=300)


def set_choices(new: dict):
    ss.choices[key] = new
    st.rerun()


# ---------------- explore ----------------
def explore_view():
    st.header("Explore")
    cats = [c for c in df.columns if groups(df, c) is not None and df[c].nunique() > 1]
    if not cats:
        st.info("There are no columns to group by in this table.")
        return
    ranked = [f.column for f in an.findings if f.kind == "driver" and f.column in cats]
    order = [*ranked, *[c for c in cats if c not in ranked]]
    COUNT = "Number of rows"
    c = st.columns(3)
    measures = [*([focus.column] if focus else []), *[o for o in options if not focus or o != focus.column], COUNT]
    m = c[0].selectbox("Measure", measures, format_func=lambda v: v if v == COUNT else ui.pretty(focus.title if focus and v == focus.column else ("Average " if focus_for(df, v).kind == "average" else "Share with ") + v))
    splits, want = [o for o in order if o != m], ss.pop(f"set_by:{key}", None)
    if want in splits:
        ss[f"by:{key}:{m}"] = want
    by = c[1].selectbox("Split by", splits, format_func=ui.pretty, key=f"by:{key}:{m}")
    then = c[2].selectbox("Then by", ["Nothing", *[o for o in order if o not in (m, by)]], format_func=ui.pretty)
    slicers = [x for x in cats if not is_number(df[x]) and df[x].nunique() <= 60][:6]
    d = df
    if slicers:
        with st.popover("Filter the rows"):
            for x in slicers:
                pick = st.multiselect(ui.pretty(x), sorted(df[x].dropna().astype(str).unique()), key=f"slice:{key}:{x}")
                if pick:
                    d = d[d[x].astype(str).isin(pick)]
    if len(d) < 5:
        st.warning("Fewer than 5 rows match these filters.")
        return
    mf = None if m == COUNT else (focus if focus and m == focus.column else focus_for(df, m, noun=noun))
    fmt = mf.show if mf else (lambda v: f"{v:,.0f}")
    whole = float(mf.values(df).mean()) if mf else len(df)
    now = float(mf.values(d).mean()) if mf else len(d)
    k = st.columns(3)
    part = len(d) < len(df)
    k[0].metric("Rows", f"{len(d):,}", f"{len(d) / len(df):.0%} of the table" if part else None, delta_color="off", delta_arrow="off")
    if mf:
        gap = f"{(now - whole) * 100:+.1f} points against the whole table" if mf.kind == "share" else f"{now / whole - 1:+.1%} against the whole table" if whole else None
        k[1].metric(ui.pretty(mf.title), fmt(now), gap if part else None, delta_color="off")
    if mf:
        t = breakdown(d, mf, by)
    else:
        t = groups(d, by).astype(str).value_counts().rename_axis("group").reset_index(name="rows").assign(value=lambda z: z["rows"])
    t = t.head(26)
    picked = st.plotly_chart(ui.bar_chart(t["group"], t["value"], [fmt(v) for v in t["value"]], [f"{fmt(v)}, {r:,.0f} rows" for v, r in zip(t["value"], t["rows"])], None, 360,
                                 ui.pretty(f"{mf.title if mf else COUNT} by {by}"), reference=now if mf else None), width="stretch", key=f"ex_bar:{m}:{by}", on_select="rerun", selection_mode="points")
    st.caption("Click a bar to open up the rows behind it.")
    small = t[t["rows"] < 30]
    if len(small):
        st.caption(f"Read with care, fewer than 30 rows: {', '.join(small['group'].astype(str).head(8))}.")
    points = picked.selection.points if picked else []
    if points and points[0]["point_index"] < len(t):
        inside(d, by, str(t["group"].iloc[points[0]["point_index"]]))
    if then != "Nothing":
        a, b2 = groups(d, by), groups(d, then)
        y = mf.values(d) if mf else pd.Series(1.0, index=d.index)
        g = pd.DataFrame({"a": a.astype(str), "b": b2.astype(str), "y": y}).dropna()
        ta = [str(v) for v in (a.cat.categories if hasattr(a, "cat") else g["a"].value_counts().index)][:15]
        tb = [str(v) for v in (b2.cat.categories if hasattr(b2, "cat") else g["b"].value_counts().index)][:12]
        n = g.pivot_table(index="a", columns="b", values="y", aggfunc="size").reindex(index=ta, columns=tb)
        v = (g.pivot_table(index="a", columns="b", values="y", aggfunc="mean").reindex(index=ta, columns=tb) if mf else n).where(n >= (15 if mf else 1))
        heat = go.Figure(go.Heatmap(z=v.to_numpy(dtype=float), x=tb, y=ta, colorscale=[[0, "#02204a"], [1, ui.BAR]], xgap=2, ygap=2, showscale=False,
                                    text=[["" if pd.isna(x) else fmt(x) for x in r] for r in v.to_numpy(dtype=float)], texttemplate="%{text}",
                                    customdata=n.fillna(0).to_numpy(), hovertemplate="%{y}, %{x}<br>%{text}, %{customdata:,.0f} rows<extra></extra>"))
        heat = ui.style(heat, 120 + 38 * len(ta), ui.pretty(f"{by} and {then} together"))
        heat.update_yaxes(autorange="reversed", type="category")
        heat.update_xaxes(type="category")
        st.plotly_chart(heat, width="stretch", key="ex_heat")
        if mf:
            st.caption("Cells with fewer than 15 rows are left empty.")
    left, right = st.columns(2)
    dates = date_columns(d)
    if dates:
        s = month_series(d, dates[0], mf)
        line = go.Figure(go.Scatter(x=s["month"], y=s["value"], mode="lines+markers", line=dict(width=2, color=ui.BAR), customdata=[f"{fmt(v)}, {r:,.0f} rows" for v, r in zip(s["value"], s["rows"])],
                                    hovertemplate="%{x|%b %Y}<br>%{customdata}<extra></extra>"))
        line = ui.style(line, 320, ui.pretty(f"{mf.title if mf else COUNT} by month"))
        line.update_yaxes(rangemode="tozero", tickformat=".0%" if mf and mf.kind == "share" else None)
        left.plotly_chart(line, width="stretch", key="ex_line")
    nums = [x for x in df.columns if is_number(df[x]) and df[x].nunique() > 8 and not is_id(df[x], x)]
    if nums:
        spot = right if dates else left
        x = spot.selectbox("See the spread of", nums, format_func=ui.pretty)
        hist = ui.style(go.Figure(go.Histogram(x=d[x], nbinsx=40, marker_color=ui.BAR, hovertemplate="%{x}<br>%{y:,} rows<extra></extra>")), 250)
        spot.plotly_chart(hist, width="stretch", key="ex_hist")
        q = d[x].quantile([.05, .5, .95])
        spot.caption(f"Half the rows are at or under {num(q[.5])}. The middle 90% run from {num(q[.05])} to {num(q[.95])}.")


def inside(d: pd.DataFrame, by: str, group: str):
    """What is behind one bar: its rows, and how they differ from all the others."""
    mask = (groups(d, by).astype(str) == group).to_numpy()
    a, b = d[mask], d[~mask]
    with st.container(border=True, key="find_inside"):
        st.subheader(ui.pretty(f"Inside {by}: {group}"))
        if min(len(a), len(b)) >= 10:
            r = compare(a, b, (by,))
            lines = []
            for z in r.changes[:4]:
                fmt = (lambda v: f"{v:.0%}") if z.kind == "share" else (lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}")
                lines.append(f"- **{ui.pretty(z.column)}{f' is {z.value}' if z.kind == 'share' else ', on average'}:** {fmt(z.a)} here, {fmt(z.b)} in the rest")
            st.markdown(ui.safe("\n".join(lines)) if lines else "These rows look like all the others in every column.")
        st.dataframe(a.head(200), hide_index=True, width="stretch", height=240)
        st.download_button(f"Download these {len(a):,} rows", a.head(300_000).to_csv(index=False).encode(), "rows.csv", "text/csv")


# ---------------- compare ----------------
def compare_view():
    st.header("Compare")
    st.markdown('<p class="note">Pick two sets of rows. ADA checks every column and ranks what is different between them.</p>', unsafe_allow_html=True)
    FILE = "Another file"
    cats = [c for c in df.columns if not is_number(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]) and 2 <= df[c].nunique() <= 60]
    pairs = [c for c in df.columns if is_number(df[c]) and set(df[c].dropna().unique()) == {0, 1}]
    dates = date_columns(df)
    ways = [*(["Two groups"] if cats or pairs else []), *(["Two periods"] if dates else []), FILE]
    way = st.segmented_control("Compare", ways, default=ways[0], key=f"cmp:{key}", label_visibility="collapsed") or ways[0]
    if way == "Two groups":
        c = st.columns(3)
        found = [f.column for f in an.findings if f.kind == "driver"]
        first = [z for z in [*([focus.column] if focus else []), *found] if z in cats or z in pairs]
        by = c[0].selectbox("Column", list(dict.fromkeys([*first, *cats, *pairs])), format_func=ui.pretty, key=f"cmp_by:{key}")
        g = df[by].map({0: "No", 1: "Yes"}).astype("string") if by in pairs else df[by].astype("string")
        vals = g.value_counts().index.tolist()
        x = c[1].selectbox("First group", vals, key=f"cmp_a:{key}:{by}")
        y = c[2].selectbox("Second group", [v for v in vals if v != x] + ["Everyone else"], key=f"cmp_b:{key}:{by}:{x}")
        a, b, na, nb, skip = df[g == x], df[g != x] if y == "Everyone else" else df[g == y], x, y, (by,)
    elif way == "Two periods":
        c = st.columns(3)
        by = c[0].selectbox("Date", dates, format_func=ui.pretty)
        when = pd.to_datetime(df[by], errors="coerce").dt.to_period("M")
        months = [str(v) for v in sorted(when.dropna().unique())]
        if len(months) < 2:
            st.info("This date covers only one month.")
            return
        x = c[1].selectbox("First month", months, index=max(0, len(months) - 2))
        y = c[2].selectbox("Second month", months, index=len(months) - 1)
        a, b, na, nb, skip = df[when.astype(str) == x], df[when.astype(str) == y], x, y, (by,)
    else:
        other = ss.get(f"other:{key}")
        if not other:
            st.caption("Drop in the other version of this table, such as last month's export.")
            if ss.get("other_error"):
                st.error(ss.other_error)
            try:
                got = zone(f"other:{key}:{ss.setdefault('drops', 0)}", one=True)
                if not got:
                    return
                ss[f"other:{key}"], ss.other_error = (got[0].name, review(got[0].table().df, {})[1]), ""
            except Exception as e:  # noqa: BLE001
                ss.other_error = f"I could not read that file: {e}"
            ss.drops += 1
            st.rerun()
        if st.button("Use a different file"):
            ss.pop(f"other:{key}")
            st.rerun()
        a, b, na, nb, skip = other[1], df, other[0], "this table", ()
    if min(len(a), len(b)) < 10:
        st.warning("One side has fewer than 10 rows, so a comparison would be mostly chance.")
        return
    r = compare(a, b, skip)
    k = st.columns(3)
    k[0].metric(f"Rows, {na}", f"{r.rows_a:,}")
    k[1].metric(f"Rows, {nb}", f"{r.rows_b:,}", f"{r.rows_b / r.rows_a - 1:+.0%}" if way != "Two groups" else None, delta_color="off")
    k[2].metric("Columns that differ", f"{len(r.changes)} of {len(r.changes) + len(r.same)}")
    if r.only_a or r.only_b:
        st.warning(" ".join([f"Only in {na}: {ui.pretty(', '.join(r.only_a))}." if r.only_a else "", f"Only in {nb}: {ui.pretty(', '.join(r.only_b))}." if r.only_b else ""]))
    if not r.changes:
        st.success("No column differs by more than chance would explain.")
        return
    out = []
    for i, z in enumerate(r.changes[:10], 1):
        fmt = (lambda v: f"{v:.0%}") if z.kind == "share" else (lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}")
        gap = f"{fmt(z.a)} in {na}, {fmt(z.b)} in {nb}"
        head = f"{z.column} is {z.value}: {gap}" if z.kind == "share" else f"Average {z.column}: {gap}"
        t = pd.DataFrame({"group": [str(na), str(nb)], "value": [z.a, z.b], "rows": [r.rows_a, r.rows_b]})
        out.append(f'<div class="find"><div class="no">{i}</div><div><h4>{ui.html.escape(ui.pretty(head))}</h4><p><span class="tag">{z.level} difference</span></p></div><div class="viz">{ui.bars(t, fmt, str(nb))}</div></div>')
    st.markdown("".join(out), unsafe_allow_html=True)
    if r.same:
        st.markdown(f'<p class="note"><b>No real difference:</b> {ui.html.escape(ui.pretty(", ".join(r.same)))}.</p>', unsafe_allow_html=True)
    st.markdown('<p class="note">This shows what differs, not why.</p>', unsafe_allow_html=True)
    st.download_button("Download the comparison", pd.DataFrame([{"column": z.column, "measure": z.kind, "category": z.value, str(na): z.a, str(nb): z.b, "effect": round(z.size, 3)} for z in r.changes]).to_csv(index=False).encode(), "comparison.csv", "text/csv")


# ---------------- ask ----------------
def render_local(r, i):
    st.markdown(ui.safe(r.text))
    st.caption(ui.safe(f"I read that as: {r.read_as}." + (f" I did not use: {', '.join(r.unused)}." if r.unused else "")))
    if r.chart in ("bar", "line") and len(r.df) > 1:
        t = r.df.head(26)
        fmt = (lambda v: f"{v:.1%}") if r.share else (lambda v: f"{v:,.0f}" if abs(v) >= 100 or float(v).is_integer() else f"{v:,.2f}")
        t = t[t[r.y].notna()]
        hover = [f"{fmt(a)}, {int(b):,} rows" for a, b in zip(t[r.y], t["n_rows"])] if "n_rows" in t else [fmt(a) for a in t[r.y]]
        if r.chart == "bar":
            names = t[r.x].map(lambda v: "blank" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v))
            fig = ui.bar_chart(names, t[r.y], [fmt(v) for v in t[r.y]], hover)
        else:
            fig = ui.style(go.Figure(go.Scatter(x=t[r.x], y=t[r.y], mode="lines+markers", line=dict(width=2, color=ui.BAR), customdata=hover, hovertemplate="%{x|%d %b %Y}<br>%{customdata}<extra></extra>")))
            fig.update_yaxes(rangemode="tozero", tickformat=".0%" if r.share else None)
        st.plotly_chart(fig, width="stretch", key=f"lc{i}")
    with st.expander("Show the working"):
        if r.sql:
            st.code(r.sql, language="sql", wrap_lines=True)
        st.dataframe(r.df, hide_index=True, width="stretch")
        st.caption("Worked out from the table directly. No AI was used.")


def driver_chart(d, height: int = 320):
    t = d.table.head(8).iloc[::-1]
    good = (t.contribution > 0) == (d.metric.better == "up")
    fig = go.Figure(go.Bar(x=t.contribution, y=t.segment, orientation="h", width=0.6, marker_color=[ui.GOOD if g else ui.WORSE for g in good],
                           text=[d.metric.show(v, True) for v in t.contribution], textposition="outside", cliponaxis=False, customdata=[[d.metric.show(a), d.metric.show(b)] for a, b in zip(t.before, t.after)],
                           hovertemplate="%{y}: %{customdata[0]} to %{customdata[1]}<extra></extra>"))
    fig = ui.style(fig, height, f"What moved {d.metric.label.lower()}, by {d.split_by}")
    fig.update_layout(margin_r=80)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False)
    return fig


def render_ai(a, i, elapsed=None):
    if a.asked:
        st.caption(f"Understood as: {a.question}")
    st.markdown(ui.safe(a.text))
    if a.drivers:
        st.plotly_chart(driver_chart(a.drivers), width="stretch", key=f"d{i}")
    if a.sql and a.sql.ok:
        if a.sql.key_figure:
            st.metric("Key figure", a.sql.key_figure)
        fig = chart_for(a.sql.df, a.sql.chart)
        if fig is not None:
            st.plotly_chart(ui.style(fig, 360, fig.layout.title.text), width="stretch", key=f"c{i}")
        with st.expander("Show the working"):
            st.code(a.sql.sql, language="sql", wrap_lines=True)
            if a.sql.assumptions:
                st.caption(ui.safe(f"Assumptions: {a.sql.assumptions}"))
            st.dataframe(a.sql.df, hide_index=True, width="stretch")
            for n, att in enumerate(a.sql.attempts[:-1], 1):
                st.caption(ui.safe(f"Attempt {n} failed: {att['error']}"))
            st.caption("The SQL was written by AI, checked by the SQL guard and run on the table.")
    if a.rag and a.rag.citations:
        with st.expander(f"Sources ({len(a.rag.citations)} cited)"):
            for sid, c in a.rag.citations:
                st.markdown(f'<div class="src"><b>[{sid}] {c.source}, page {c.page}</b><br>{ui.html.escape(c.text[:420])}…</div>', unsafe_allow_html=True)
    if a.trace:
        st.caption(f"{len(a.trace)} AI call{'s' * (len(a.trace) > 1)}{f', {elapsed:.1f} s' if elapsed else ''}")


def respond(q: str, store: DataStore, own: DataStore, messages: list) -> dict:
    """Read the question from the table itself when that is enough; bring in AI only when it is not."""
    company = source == COMPANY
    turns = [(messages[i]["content"], messages[i + 1]["said"]) for i in range(len(messages) - 1) if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant" and messages[i + 1].get("said")]
    if focus and not company and re.search(r"\b(why|driv\w+|affect\w*|influenc\w*|factors?|matters?|explains?|causes?|reasons?)\b", q.lower()):
        top = [f for f in an.findings if f.kind in ("driver", "pocket", "trend")][:3]
        if top:
            return {"role": "assistant", "kind": "drivers", "findings": top, "said": " ".join(f.title for f in top)}
    local = read(q, df, own, table_name, focus, info.get("aliases"), raw)
    understood = local is not None and not local.unused and not points_back(q)
    follow = bool(turns) and (points_back(q) or (is_follow_up(q) and not understood))  # a short question can still be complete
    if follow:
        local = None
    if local and not local.unused and not company:
        return {"role": "assistant", "kind": "local", "r": local, "said": local.text}
    problem = ""
    if llm is None:
        problem = "The AI is not connected here, so I can only answer from the table itself."
    elif ss.asked >= MAX_QUESTIONS:
        problem = f"You have used the {MAX_QUESTIONS} AI questions for this session. Refresh the page to start again."
    else:
        cache, ck = answer_cache(), (key, choices, q.strip().lower()) if source != OWN and not follow else None
        t0 = time.time()
        try:
            a = cache.get(ck) if ck else None
            a = a or answer(q, store, index, llm, turns, metrics)
            ss.asked += 1
            if ck:
                cache[ck] = a
            return {"role": "assistant", "kind": "ai", "a": a, "t": time.time() - t0, "said": a.text}
        except LLMUnavailable:
            problem = "The AI service is busy right now."
    d = from_question(q, store, metrics) if metrics else None
    if d:
        return {"role": "assistant", "kind": "root", "d": d, "note": problem, "said": d.headline()}
    if index.chunks and not (local and not local.unused):
        return {"role": "assistant", "kind": "passages", "hits": index.search(q, 3, "keyword"), "note": problem, "said": ""}
    if local:
        return {"role": "assistant", "kind": "local", "r": local, "note": problem if company or local.unused else "", "said": local.text}
    return {"role": "assistant", "kind": "stuck", "note": problem, "said": ""}


def ask_view():
    st.header("Ask")
    own = active_store(key, choices, df)
    store = company_store() if source == COMPANY else own  # company questions may need every table
    msgs = ss.chats.setdefault(key, [])
    last = msgs[-1] if msgs and msgs[-1]["role"] == "assistant" else None
    said = ui.pretty(re.sub(r"[*_`#\[\]]", "", last.get("said") or "I could not work that one out from this table.")) if last else "Ask out loud, or type in the bar below. I will answer both ways."
    heard(ui.core(status, side=True, say=said[:420], say_id=f"{key}:{len(msgs)}" if last and ss.pop("aloud", False) else "", size=190, key=f"core_ask:{key}"))
    st.markdown('<p class="note">Ask in plain English. Counts, averages, shares, rankings, filters and trends are worked out from the table without AI. Harder questions, and anything about documents, go to AI.</p>', unsafe_allow_html=True)
    if not msgs:
        cols = st.columns(2)
        for i, q in enumerate(suggestions()):
            cols[i % 2].button(q, width="stretch", key=f"ex{i}", on_click=go_to, args=("Ask", q))
    for i, m in enumerate(msgs):
        with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/radio_button_checked:"):
            if m["role"] == "user":
                st.markdown(ui.safe(m["content"]))
                continue
            if m.get("note"):
                st.warning(m["note"])
            if m["kind"] == "local":
                render_local(m["r"], i)
            elif m["kind"] == "ai":
                render_ai(m["a"], i, m.get("t"))
            elif m["kind"] == "root":
                st.markdown(ui.safe(m["d"].headline()))
                st.plotly_chart(driver_chart(m["d"]), width="stretch", key=f"rc{i}")
                st.caption("Calculated from the metric's definition. No AI was used.")
            elif m["kind"] == "passages":
                st.markdown("These are the closest passages in the documents:")
                for c, _ in m["hits"]:
                    st.markdown(f'<div class="src"><b>{c.source}, page {c.page}</b><br>{ui.html.escape(c.text)}</div>', unsafe_allow_html=True)
            elif m["kind"] == "drivers":
                st.markdown(ui.safe(f"These columns go with the biggest differences in **{ui.pretty(focus.title.lower())}**:"))
                st.markdown("".join(ui.finding(n, f, show, lit_group(f)) for n, f in enumerate(m["findings"], 1)), unsafe_allow_html=True)
                st.caption("The table shows where the difference is. It cannot prove why. No AI was used.")
            else:
                st.markdown("I could not work that one out from this table. Try naming a column and what you want to know about it, for example "
                            f"*{ui.safe(suggestions()[0])}* The columns are {ui.pretty(', '.join(df.columns[:14]))}.")
    q = ss.pop("pending", None)
    if q:
        msgs.append({"role": "user", "content": q})
        with st.spinner("Working it out"):
            msgs.append(respond(q, store, own, msgs[:-1]))
        st.rerun()
    if msgs and st.button("Clear the conversation"):
        ss.chats[key] = []
        st.rerun()


@st.cache_resource(show_spinner=False, max_entries=6)
def active_store(key: str, choices: tuple, _df: pd.DataFrame) -> DataStore:
    s = DataStore()
    s.add(table_name, _df)
    return s


def suggestions() -> list[str]:
    if info.get("ask"):
        return info["ask"]
    cats = [c for c in df.columns if not is_number(df[c]) and 1 < df[c].nunique() <= 30 and (not focus or c != focus.column)]
    nums = [c for c in df.columns if is_number(df[c]) and df[c].nunique() > 8]
    out = []
    if nums and cats:
        out.append(f"Average {ui.pretty(nums[0])} by {ui.pretty(cats[0])}")
    if cats:
        out.append(f"How many rows by {ui.pretty(cats[-1])}?")
    if focus:
        out.append(f"What drives {ui.pretty(focus.column)}?")
    return [*out, "Which columns have blanks?"]


# ---------------- predict ----------------
def predict_view():
    st.header("Predict")
    if not focus:
        st.info("Prediction needs a yes/no or number column to aim at.")
        return
    c1, c2 = st.columns([3, 1.3], vertical_alignment="bottom")
    left_out = c1.multiselect("Columns to leave out", [c for c in df.columns if c != focus.column], format_func=ui.pretty, key=f"out:{key}",
                              help="Leave out anything you would only know after the outcome. It makes a model look good and fail in real use.")
    personal = c2.toggle("Use personal characteristics", value=False, help="Gender, age and similar are left out by default. A model that uses them can treat people unfairly.")
    try:
        m = cached_model(key, choices, focus.column, personal, tuple(sorted({*left_out, *an.same})), df, focus)
    except ValueError as e:
        st.info(str(e))
        return
    share = focus.kind == "share"
    a, b = st.columns([1, 2.6], vertical_alignment="center")
    a.markdown(f'<div class="big">{max(m.score, 0):.0%}</div><p class="note">{"ranked correctly" if share else "of the variation explained"}</p>', unsafe_allow_html=True)
    b.markdown(f'<p class="say">{ui.html.escape(ui.pretty(m.verdict))}</p>', unsafe_allow_html=True)
    if m.leak:
        st.warning(f"That is too good to trust without a check. **{ui.pretty(m.leak)}** may be recorded after the outcome, or be another form of it. Leave it out above and see what remains.")
    l, r = st.columns(2, gap="large")
    with l:
        t = m.importance[m.importance["importance"] > 0.001].head(8)
        t = t if len(t) else m.importance.head(3)
        tot = max(t["importance"].sum(), 1e-9)
        st.plotly_chart(ui.bar_chart([ui.pretty(c) for c in t["column"]], t["importance"] / tot, [f"{v / tot:.0%}" for v in t["importance"]], [f"{v / tot:.0%} of the signal" for v in t["importance"]],
                                     ui.pretty(t["column"].iloc[0]), 340, "Where the signal comes from"), width="stretch", key="pr_imp")
    with r:
        if share:
            f3 = float(m.lift["found"].iloc[2])
            fig = go.Figure([go.Scatter(x=list(range(0, 101, 10)), y=[0, *m.lift["found"]], mode="lines+markers", line=dict(color=ui.BAR, width=2), name="Model's order", hovertemplate="Check the top %{x}%<br>find %{y:.0%}<extra></extra>"),
                             go.Scatter(x=[0, 100], y=[0, 1], mode="lines", line=dict(color=ui.MUTED, dash="dot", width=1), name="Random order", hoverinfo="skip")])
            fig = ui.style(fig, 340, ui.pretty(f"The model's top 30% holds {f3:.0%} of them"))
            fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0), title_font_size=15)
            fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
            fig.update_xaxes(ticksuffix="%")
        else:
            fig = ui.bar_chart(m.lift["group"], m.lift["value"], [focus.show(v) for v in m.lift["value"]], [f"actual average {focus.show(v)}" for v in m.lift["value"]], None, 340,
                               ui.pretty(f"Actual {focus.column}, from highest to lowest prediction"))
        st.plotly_chart(fig, width="stretch", key="pr_lift")
    st.subheader("Try a case")
    top = [c for c in m.importance["column"].head(6)]
    row, cols = {}, st.columns(3)
    for i, c in enumerate(top):
        box = cols[i % 3]
        if is_number(df[c]):
            s = df[c].dropna()
            lo, hi = float(s.quantile(.01)), float(s.quantile(.99))
            whole = bool((s % 1 == 0).all())
            if hi > lo:
                v = float(np.clip(m.defaults[c], lo, hi))
                row[c] = box.slider(ui.pretty(c), int(lo) if whole else lo, int(np.ceil(hi)) if whole else hi, int(v) if whole else v, key=f"try:{key}:{c}")
        else:
            opts = df[c].astype("string").fillna("blank").astype(str).value_counts().index.tolist()
            row[c] = box.selectbox(ui.pretty(c), opts, key=f"try:{key}:{c}")
    guess = m.predict(row)
    if share:
        ratio = guess / an.overall if an.overall else 1
        words = "about average" if 0.8 <= ratio <= 1.25 else f"{ratio:.1f} times the average" if ratio > 1 else "below average"
        g1, g2 = st.columns([1, 4], vertical_alignment="center")
        g1.markdown(f'<div class="ring" style="--p:{guess * 100:.0f}"><b>{guess:.0%}</b></div>', unsafe_allow_html=True)
        g2.markdown(f'<p class="say">Estimated chance: <b>{guess:.0%}</b>, {words} ({focus.show(an.overall)} overall).</p>', unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="say">Estimate: <b>{focus.show(guess)}</b>, against an average of {focus.show(an.overall)}.</p>', unsafe_allow_html=True)
    skip = "; ".join(f"{ui.pretty(k)} ({v})" for k, v in m.left_out.items())
    st.markdown(f'<p class="note">Gradient-boosted trees, trained on {m.n_train:,} rows and scored on {m.n_test:,} it never saw.{" Left out: " + ui.html.escape(skip) + "." if skip else ""} '
                'It shows what goes together in this data, not what would happen if you changed something. Do not use it alone for decisions about people.</p>', unsafe_allow_html=True)


# ---------------- root cause (needs governed metrics) ----------------
def root_view():
    st.header("Root cause")
    st.markdown('<p class="note">Pick a metric and two periods. ADA tries every split of the data and shows the one that isolates the change best. It is arithmetic, so the parts add up to the real change.</p>', unsafe_allow_html=True)
    periods = [quarter(y, k) for y in (2025, 2026) for k in (1, 2, 3, 4) if (y, k) < (2026, 4)] + [month(2026, k) for k in range(1, 12)]
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("Metric", list(metrics.metrics), format_func=lambda k: metrics.metrics[k].label)
    before = c2.selectbox("From", periods, index=5, format_func=lambda p: p.label)
    after = c3.selectbox("To", periods, index=6, format_func=lambda p: p.label)
    st.caption(ui.safe(f"Definition: {metrics.metrics[name].definition}"))
    try:
        d = explain(company_store(), metrics.metrics[name], before, after)
    except ValueError as e:
        st.warning(str(e))
        return
    st.success(ui.safe(d.headline()))
    st.plotly_chart(driver_chart(d, 380), width="stretch", key="why_chart")
    split = st.selectbox("See another split", list(d.all_splits), index=list(d.all_splits).index(d.split_by))
    st.dataframe(d.all_splits[split].round(4), hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="percent") for k in ("share_of_base", "share_of_change")})
    st.caption("For rates, the contribution has two parts: the segment's own rate changed, or its share of the total changed.")


# ---------------- hand over ----------------
def handover_view():
    st.header("Hand over")
    st.markdown('<p class="note">Everything you approved, as files you can send, open or rerun.</p>', unsafe_allow_html=True)
    file = info.get("file") or ss.get(f"name:{active}", f"{active}.csv")
    model = None
    if focus:
        try:
            model = cached_model(key, choices, focus.column, False, tuple(sorted(an.same)), df, focus)
        except ValueError:
            pass
    sk = f"summary:{key}:{choices}:{focus.column if focus else ''}"
    if llm and an.findings and not ss.get(sk) and st.button("Write a summary with AI"):
        facts = "\n".join(f"- {f.title}. {f.detail} ({f.level} effect)" for f in an.findings[:6])
        try:
            with st.spinner("Writing"):
                ss[sk] = llm.text("Write a summary of these findings for a manager: 3 or 4 plain sentences, no headings, no bullets. Use only the facts given, keep every number exactly, "
                                  f"and do not claim that anything causes anything.\n{facts}", "summary")
            ss.asked += 1
            st.rerun()
        except LLMUnavailable:
            st.warning("The AI service is busy right now. The report is complete without it.")
    page = handover.report(info.get("title", ui.pretty(active).capitalize()), len(df), df.shape[1], (sum(s["ready_before"] for s in status), sum(s["ready"] for s in status), len(status)), fixes, an,
                           model.verdict if model else "", ss.get(sk, ""), info.get("source", ""))
    stem = clean_name(active)
    files = [("Report", "One page for the people who asked. Opens in any browser and prints cleanly.", page, f"{stem}_report.html", "text/html"),
             ("Excel workbook", "Findings, the cleaned table and a log of every fix.", workbook_bytes(key, choices, focus.column if focus else None, df, fixes, an), f"{stem}_ada.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
             ("Jupyter notebook", "Loads the original file, repeats the cleaning, checks the findings and trains the model.", handover.notebook(file, fixes, an, model.features if model else None, source == OWN), f"{stem}.ipynb", "application/x-ipynb+json"),
             ("Cleaning script", "Run it on next month's file.", script(fixes, file, source == OWN).encode(), f"clean_{stem}.py", "text/x-python"),
             ("Cleaned CSV", f"{len(df):,} rows, {df.shape[1]} columns.", df.to_csv(index=False).encode(), f"{stem}_clean.csv", "text/csv")]
    for title, why, data, name, mime in files:
        a, b = st.columns([4, 1.2], vertical_alignment="center")
        a.markdown(f"**{title}**  \n<span class='note'>{why}</span>", unsafe_allow_html=True)
        b.download_button("Download", data, name, mime, key=f"dl:{name}", width="stretch")
    st.subheader("Report preview")
    body = page.decode().replace("<style>", "<style>html{background:#fff}")
    page_in_page(body, 640)


@st.cache_data(show_spinner="Building the workbook", max_entries=3)
def workbook_bytes(key: str, choices: tuple, focus_col, _df, _fixes, _an) -> bytes:
    return handover.workbook(_df, _fixes, _an)


# ---------------- under the hood ----------------
def hood_view():
    st.header("Under the hood")
    st.markdown(f"""
| Step | What does the work |
|---|---|
| **Clean** | Eleven checks written in pandas. Each fix is a line of code; the app runs that same line and exports it. |
| **Find** | Chi-squared or Kruskal-Wallis test per column, corrected for testing many columns, ranked by effect size (not by p-value). The strongest combined group is found on half the rows and measured on the other half. |
| **Ask** | A reader that matches your words to columns and values and writes SQL, no AI needed. Harder questions go to Gemini, and its SQL passes a guard (one read-only SELECT, known tables, no file access) before DuckDB runs it. |
| **Documents** | Keyword and vector search combined, answers must cite the page, uncited answers are refused. |
| **Predict** | Gradient-boosted trees scored on unseen rows, permutation importance, personal characteristics off by default, a warning when a column looks like a leak. |
| **Root cause** | Metric definitions in one YAML file, changes split into exact contributions per segment. |

[Code on GitHub]({GH}) · Built by [Manasi Rawas](https://linkedin.com/in/manasi-rawas-analytics)
""")
    st.caption(f"AI model: {llm.name}. {ss.asked} of {MAX_QUESTIONS} AI questions used this session." if llm else "The AI is not connected. Everything except harder questions, document answers and the written summary works without it.")
    path = ROOT / "ada" / "eval" / "results.json"
    if path.exists():
        res = json.loads(path.read_text())
        if "sql" in res:
            st.subheader("How often the AI part is right")
            c = st.columns(5)
            for box, (label, v) in zip(c, [("Text to SQL", res["sql"]["execution_accuracy"]), ("Document answers", res["rag"]["answer_accuracy"]), ("Citations", res["rag"]["citation_accuracy"]),
                                           ("Correct refusals", res["rag"]["refusal_accuracy"]), ("Routing", res["routing"]["accuracy"])]):
                box.metric(label, f"{v:.0%}")
            st.caption(f"Measured on the Nimbus company with {res.get('model')}, {str(res.get('generated_at_full'))[:10]}: {len(res['sql']['cases'])} SQL, {len(res['rag']['cases'])} document and {len(res['routing']['cases'])} routing questions with known answers.")
            for k, label in (("sql", "SQL questions"), ("rag", "Document questions")):
                with st.expander(label):
                    st.dataframe(pd.DataFrame(res[k]["cases"]), hide_index=True, width="stretch")
    if index.chunks:
        st.subheader("Search the documents")
        q = st.text_input("Search for", "How long is customer data kept after cancellation?" if source == COMPANY else "")
        if q:
            for c, _ in index.search(q, 4, "hybrid"):
                st.markdown(f'<div class="src"><b>{c.source}, page {c.page}</b><br>{ui.html.escape(c.text)}</div>', unsafe_allow_html=True)


SAYS = {"Clean": "Every fix is yours to keep or undo.", "Explore": "Click any bar and I will open up the rows behind it.", "Compare": "Pick two sides and I will tell you what is different.",
        "Predict": "Move the sliders at the bottom and watch the estimate change.", "Root cause": "Pick a metric and two periods.", "Hand over": "Your work, ready to send.", "Under the hood": "This is how I work."}
if view in SAYS:  # ADA comes along to every screen
    heard(ui.core(status, side=True, say=SAYS[view], size=130, key=f"core_side:{key}"))
TELL = 'Tell ADA what to do: ask a question, or try "predict", "clean" or "compare … and …"'
if view == "Ask":        # pinned by Streamlit, which keeps the newest answer in sight
    said = st.chat_input(TELL, key="bar_ask")
else:                    # pinned by the page's own styles, because Streamlit's version scrolls every page to its end
    with st.container(key="bar"):
        said = st.chat_input(TELL, key="bar_any")
if said:
    tell(said)
    st.rerun()
{"Briefing": briefing, "Clean": clean_view, "Explore": explore_view, "Compare": compare_view, "Ask": ask_view, "Predict": predict_view, "Root cause": root_view, "Hand over": handover_view, "Under the hood": hood_view}[view]()

ease_memory()
