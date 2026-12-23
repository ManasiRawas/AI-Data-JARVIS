"""
JARVIS - AI Data Analyst
Ask questions about your data (text-to-SQL) and your documents (RAG with citations).

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from jarvis.datastore import DataStore, read_table
from jarvis.documents import DocIndex
from jarvis.drivers import explain
from jarvis.llm import GeminiLLM, LLMUnavailable
from jarvis.memory import is_follow_up
from jarvis.metrics import MetricStore, month, quarter
from jarvis.orchestrator import answer
from jarvis.profiling import auto_charts, profile
from jarvis.report import chart_for, pdf_report

ROOT = Path(__file__).parent
MAX_QUESTIONS = 30
GH = "https://github.com/ManasiRawas/AI-Data-JARVIS"

st.set_page_config(page_title="JARVIS · AI Data Analyst", page_icon="🤖", layout="wide")
try:  # Streamlit Cloud secrets -> environment
    for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_FALLBACK_MODELS", "GEMINI_EMBED_MODEL"):
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

st.markdown("""
<style>
.block-container{padding-top:1.6rem}
.hero{background:linear-gradient(120deg,#0f172a,#1e3a8a 60%,#4f46e5);color:#fff;padding:22px 28px;border-radius:16px;margin-bottom:14px}
.hero h1{color:#fff;margin:0;font-size:2rem}.hero p{margin:.35rem 0 0;opacity:.9}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;font-weight:600;margin-right:6px}
.b-data{background:#e0e7ff;color:#3730a3}.b-docs{background:#dcfce7;color:#166534}.b-both{background:#fef3c7;color:#92400e}.b-general{background:#f1f5f9;color:#334155}
.src{border-left:3px solid #4f46e5;padding:6px 12px;margin:6px 0;background:#f8fafc;border-radius:6px;font-size:.88rem}
</style>
<div class="hero"><h1>🤖 JARVIS · AI Data Analyst</h1>
<p>Ask questions in plain English. JARVIS writes and runs SQL on your tables, answers from your documents with citations,
and explains how they connect. Every answer shows its working.</p></div>""", unsafe_allow_html=True)


# ---------------- resources ----------------
@st.cache_resource(show_spinner=False)
def demo_tables() -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_csv(p) for p in sorted((ROOT / "data" / "demo").glob("*.csv"))}


@st.cache_resource(show_spinner="Indexing the demo documents…")
def demo_index(use_ai: bool) -> DocIndex:
    llm = get_llm() if use_ai else None
    return DocIndex.from_files([(p.name, p.read_bytes()) for p in sorted((ROOT / "docs" / "demo").glob("*.pdf"))], llm)


@st.cache_resource(show_spinner=False)
def demo_metrics() -> MetricStore:
    return MetricStore.load(ROOT / "data" / "demo" / "metrics.yaml")


@st.cache_resource(show_spinner=False)
def answer_cache() -> dict:
    return {}


def get_llm():
    if "llm" not in st.session_state:
        try:
            st.session_state.llm = GeminiLLM()
        except LLMUnavailable:
            st.session_state.llm = None
    return st.session_state.llm


def build_store(tables: dict[str, pd.DataFrame]) -> DataStore:
    s = DataStore()
    for n, df in tables.items():
        s.add(n, df)
    return s


llm = get_llm()
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("asked", 0)

# ---------------- sidebar: workspace ----------------
with st.sidebar:
    st.subheader("Workspace")
    mode = st.radio("Data source", ["Demo company (Nimbus Analytics)", "My own files"], label_visibility="collapsed")
    if mode.startswith("Demo"):
        if ss.get("ws") != "demo":
            ss.ws, ss.store, ss.index, ss.messages = "demo", build_store(demo_tables()), demo_index(llm is not None), []
        st.caption("A fictional B2B SaaS company: 3 tables (customers, invoices, support tickets) and 6 PDFs "
                   "(metrics handbook, pricing policy, CS playbook, security policy, Q2 and Q3 board reports).")
    else:
        tabs_up = st.file_uploader("Tables (CSV, Excel, Parquet)", type=["csv", "xlsx", "xls", "parquet"], accept_multiple_files=True)
        docs_up = st.file_uploader("Documents (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
        sig = tuple((f.name, f.size) for f in (tabs_up or []) + (docs_up or []))
        if sig and ss.get("ws") != sig:
            with st.spinner("Loading your files…"):
                tables = {}
                for f in tabs_up or []:
                    try:
                        tables[Path(f.name).stem] = read_table(f, f.name)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"{f.name}: {e}")
                ss.store = build_store(tables)
                ss.index = DocIndex.from_files([(f.name, f.getvalue()) for f in docs_up or []], llm) if docs_up else DocIndex([])
                ss.ws, ss.messages = sig, []
        elif not sig:
            ss.ws, ss.store, ss.index = "empty", DataStore(), DocIndex([])
    store: DataStore = ss.store
    index: DocIndex = ss.index
    metrics = demo_metrics() if ss.ws == "demo" else MetricStore()
    st.markdown(f"**Loaded:** {len(store.tables)} table(s), {len({c.source for c in index.chunks})} document(s)")
    for n, df in store.tables.items():
        st.caption(f"• `{n}` · {len(df):,} rows × {df.shape[1]} cols")
    st.divider()
    if llm:
        st.success(f"AI on · {llm.name}", icon="✅")
        st.caption(f"Questions this session: {ss.asked}/{MAX_QUESTIONS} · retrieval: {index.mode if index.chunks else '-'}")
    else:
        st.warning("AI is off (no API key). Profiling, insights and document search still work.", icon="⚠️")
    st.divider()
    st.markdown(f"[💻 Code on GitHub]({GH}) · [🔗 LinkedIn](https://linkedin.com/in/manasi-rawas-analytics)")
    st.caption("Built by Manasi Rawas")

tab_ask, tab_why, tab_ins, tab_search, tab_quality, tab_about = st.tabs(
    ["💬 Ask JARVIS", "🎯 Root cause", "📊 Auto insights", "🔎 Document search", "✅ Quality", "ℹ️ How it works"])


def driver_chart(d, height: int = 320):
    t = d.table.head(8).iloc[::-1]
    good = (t.contribution > 0) == (d.metric.better == "up")
    fig = go.Figure(go.Bar(x=t.contribution, y=t.segment, orientation="h", width=0.6, marker_color=["#008a17" if g else "#c8322f" for g in good],
                           text=[d.metric.show(v, True) for v in t.contribution], textposition="outside", cliponaxis=False,
                           customdata=[[d.metric.show(a), d.metric.show(b)] for a, b in zip(t.before, t.after)],
                           hovertemplate="%{y}: %{customdata[0]} → %{customdata[1]}<extra></extra>"))
    fig.update_layout(title=f"What moved {d.metric.label.lower()}, by {d.split_by}", template="plotly_white", height=height, margin=dict(l=10, r=70, t=50, b=10))
    fig.update_xaxes(visible=False)
    return fig


# ---------------- ask ----------------
def render_answer(a, elapsed: float | None = None):
    badge = {"data": "📊 Data", "docs": "📄 Documents", "both": "📊+📄 Data and documents", "general": "💬 General"}[a.route]
    st.markdown(f'<span class="badge b-{a.route}">{badge}</span><span style="color:#64748b;font-size:.8rem">{a.reason}'
                f'{f" · {elapsed:.1f}s" if elapsed else ""}</span>', unsafe_allow_html=True)
    if a.asked:
        st.caption(f"Understood as: {a.question}")
    st.markdown(a.text)
    if a.drivers:
        st.plotly_chart(driver_chart(a.drivers), width="stretch", key=f"d{id(a)}{time.time()}")
    if a.sql and a.sql.ok:
        if a.sql.key_figure:
            st.metric("Key figure", a.sql.key_figure)
        fig = chart_for(a.sql.df, a.sql.chart)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key=f"c{id(a)}{time.time()}")
        with st.expander(f"SQL and result · {len(a.sql.df):,} rows" + (f" · fixed after {len(a.sql.attempts) - 1} error(s)" if len(a.sql.attempts) > 1 else "")):
            st.code(a.sql.sql, language="sql")
            if a.sql.assumptions:
                st.caption(f"Assumptions: {a.sql.assumptions}")
            st.dataframe(a.sql.df, hide_index=True, width="stretch")
            for i, att in enumerate(a.sql.attempts[:-1], 1):
                st.caption(f"Attempt {i} failed: {att['error']}")
    if a.rag and a.rag.citations:
        with st.expander(f"Sources · {len(a.rag.citations)} cited"):
            for sid, c in a.rag.citations:
                st.markdown(f'<div class="src"><b>[{sid}] {c.source}, page {c.page}</b><br>{c.text[:420]}…</div>',
                            unsafe_allow_html=True)
    if a.trace:
        tok = sum(c.input_tokens + c.output_tokens for c in a.trace)
        with st.expander(f"Steps · {len(a.trace)} model calls · {tok:,} tokens"):
            st.dataframe(pd.DataFrame([{"step": c.purpose, "model": c.model, "seconds": round(c.seconds, 2), "tokens in": c.input_tokens, "tokens out": c.output_tokens, "ok": c.ok}
                                       for c in a.trace]), hide_index=True, width="stretch")


with tab_ask:
    if not store.tables and not index.chunks:
        st.info("Load the demo workspace or upload your own tables and documents in the sidebar.")
    examples = {
        "📊 Which region had the highest churn in Q3 2026?": "data",
        "📊 Show monthly revenue for 2026": "data",
        "📄 What is the refund policy?": "docs",
        "📄 When is an account considered at risk?": "docs",
        "📊+📄 Why did churn rise in Q3 2026, and does the data back up the board report?": "both",
        "📊+📄 Is APAC support meeting the resolution targets in the handbook?": "both",
    } if ss.ws == "demo" else {}
    if examples and not ss.messages:
        st.caption("Try one:")
        cols = st.columns(3)
        for i, q in enumerate(examples):
            if cols[i % 3].button(q, width="stretch", key=f"ex{i}"):
                ss.pending = q.split(" ", 1)[1]
    for m in ss.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🤖"):
            if m["role"] == "assistant":
                render_answer(m["answer"], m.get("t"))
            else:
                st.markdown(m["content"])
    q = st.chat_input("Ask about your data or documents…", disabled=not (store.tables or index.chunks)) or ss.pop("pending", None)
    if q:
        ss.messages.append({"role": "user", "content": q})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(q)
        with st.chat_message("assistant", avatar="🤖"):
            if llm is None:
                st.warning("The AI key isn't configured on this deployment, so I can't answer in natural language. "
                           "Use **Document search** and **Auto insights**, which work without AI.")
            elif ss.asked >= MAX_QUESTIONS:
                st.warning(f"You've reached the {MAX_QUESTIONS}-question limit for this session (it keeps the free demo "
                           "available for everyone). Refresh the page to start a new session.")
            else:
                turns = [(ss.messages[i]["content"], ss.messages[i + 1]["answer"].text) for i in range(len(ss.messages) - 2)
                         if ss.messages[i]["role"] == "user" and ss.messages[i + 1]["role"] == "assistant"]
                # a follow-up means something different in every conversation, so it is never cached
                key = (ss.ws, q.strip().lower()) if ss.ws == "demo" and not (turns and is_follow_up(q)) else None
                cache = answer_cache()
                with st.spinner("Thinking: routing, querying, retrieving…"):
                    t0 = time.time()
                    try:
                        a = cache[key] if key in cache else answer(q, store, index, llm, turns, metrics)
                    except LLMUnavailable as e:
                        a = None
                        st.error(f"{e} Please try again in a minute.")
                    elapsed = time.time() - t0
                if a is not None:
                    if key:
                        cache[key] = a
                    ss.asked += 1
                    ss.messages.append({"role": "assistant", "answer": a, "t": elapsed})
                    st.rerun()  # redraw so the conversation sits above the input box
    if ss.messages and st.button("Clear conversation"):
        ss.messages = []
        st.rerun()

# ---------------- root cause ----------------
with tab_why:
    if not metrics:
        st.info("Root-cause analysis needs governed metrics. The demo workspace has four, defined in `data/demo/metrics.yaml`.")
    else:
        st.markdown("Pick a metric and two periods. JARVIS tries every split and pair of splits and shows the one that isolates the change best. "
                    "This is arithmetic, not AI, so the parts always add up to the real change.")
        options = [quarter(y, k) for y in (2025, 2026) for k in (1, 2, 3, 4) if (y, k) < (2026, 4)] + [month(2026, k) for k in range(1, 12)]
        c1, c2, c3 = st.columns(3)
        name = c1.selectbox("Metric", list(metrics.metrics), format_func=lambda k: metrics.metrics[k].label)
        before = c2.selectbox("From", options, index=5, format_func=lambda p: p.label)
        after = c3.selectbox("To", options, index=6, format_func=lambda p: p.label)
        st.caption(f"Definition: {metrics.metrics[name].definition}")
        try:
            d = explain(store, metrics.metrics[name], before, after)
        except ValueError as e:
            st.warning(str(e))
        else:
            st.success(d.headline().replace("$", "\\$"))
            st.plotly_chart(driver_chart(d, 380), width="stretch", key="why_chart")
            split = st.selectbox("See another split", list(d.all_splits), index=list(d.all_splits).index(d.split_by))
            st.dataframe(d.all_splits[split].round(4), hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="percent") for k in ("share_of_base", "share_of_change")})
            st.caption("For rates, the contribution is a rate effect (the segment itself changed) plus a mix effect (its share of the total changed). "
                       "This shows where the change happened. Ask JARVIS why, and it adds the reasons from the documents.")

# ---------------- auto insights ----------------
with tab_ins:
    if not store.tables:
        st.info("Load tables to see automatic profiling.")
    profiles = [profile(n, df) for n, df in store.tables.items()]
    for p in profiles:
        st.subheader(f"`{p.name}`")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{p.rows:,}")
        c2.metric("Columns", p.cols)
        c3.metric("Data quality score", f"{p.quality_score}/100")
        c4.metric("Duplicate rows", f"{p.duplicates:,}")
        l, r = st.columns(2)
        with l:
            st.markdown("**Findings**")
            for f in p.findings or ["No notable patterns."]:
                st.markdown(f"- {f}")
        with r:
            st.markdown("**Data-quality issues**")
            for i in p.issues or ["None found ✅"]:
                st.markdown(f"- {i}")
        charts = auto_charts(store.tables[p.name])
        cols = st.columns(2)
        for i, fig in enumerate(charts):
            cols[i % 2].plotly_chart(fig, width="stretch", key=f"ins{p.name}{i}")
        with st.expander("Column profile"):
            st.dataframe(p.columns, hide_index=True, width="stretch")
        st.divider()
    if profiles:
        narrative = ss.get("narrative")
        if llm and st.button("✍️ Write an executive summary with AI"):
            facts = "\n".join(f"{p.name}: {p.rows} rows; findings: {p.findings}; issues: {p.issues}" for p in profiles)
            with st.spinner("Writing…"):
                narrative = llm.text(f"Write a concise executive summary (5-7 bullet points, plain text with '- ') of these "
                                     f"dataset profiles for a business audience. Only use the facts given.\n{facts}", "summary")
                ss.narrative = narrative
        if narrative:
            st.markdown(narrative)
        st.download_button("📥 Download PDF insights report", pdf_report(profiles, narrative), "jarvis_insights_report.pdf",
                           "application/pdf")

# ---------------- document search ----------------
with tab_search:
    if not index.chunks:
        st.info("Load documents to search them.")
    else:
        c1, c2 = st.columns([3, 1])
        sq = c1.text_input("Search the documents", "How long is customer data kept after cancellation?" if ss.ws == "demo" else "")
        method = c2.selectbox("Method", ["hybrid", "keyword", "dense"], help="hybrid = BM25 keywords + vector search, fused with RRF")
        if sq:
            for c, s in index.search(sq, 5, method):
                st.markdown(f'<div class="src"><b>{c.source}, page {c.page}</b> · score {s:.4f}<br>{c.text}</div>',
                            unsafe_allow_html=True)
        st.caption(f"{len(index.chunks)} chunks indexed · embeddings: {index.mode}")

# ---------------- quality ----------------
with tab_quality:
    st.subheader("How good is JARVIS? Measured, not claimed.")
    res_path = ROOT / "jarvis" / "eval" / "results.json"
    if not res_path.exists():
        st.info("No evaluation results yet. Run `python -m jarvis.eval.run`.")
    else:
        res = json.loads(res_path.read_text())
        if "sql" in res:
            c = st.columns(5)
            c[0].metric("Text-to-SQL accuracy", f"{res['sql']['execution_accuracy']:.0%}", help="Result matches the reference query")
            c[1].metric("RAG answer accuracy", f"{res['rag']['answer_accuracy']:.0%}")
            c[2].metric("Citation accuracy", f"{res['rag']['citation_accuracy']:.0%}")
            c[3].metric("Correct refusals", f"{res['rag']['refusal_accuracy']:.0%}", help="Says 'not in the documents' instead of guessing")
            c[4].metric("Routing accuracy", f"{res['routing']['accuracy']:.0%}")
            st.caption(f"Model: {res.get('model')} · full run {res.get('generated_at_full')} · {res['cost']['llm_calls']} LLM calls · "
                       f"median latency {res['cost']['median_latency_s']}s")
        else:
            st.info("The full LLM evaluation runs in GitHub Actions with the API key. Retrieval metrics below run offline.")
        r = res["retrieval"]
        st.markdown(f"**Retrieval** · {r['questions']} questions with a known answer page · embeddings: `{r['embeddings']}`")
        st.dataframe(pd.DataFrame(r["methods"]).T.rename_axis("method").reset_index(), hide_index=True, width="stretch")
        for k, label in (("sql", "Text-to-SQL cases"), ("rag", "RAG cases"), ("routing", "Routing cases"), ("follow_ups", "Follow-up cases")):
            if k in res:
                with st.expander(label):
                    st.dataframe(pd.DataFrame(res[k]["cases"]), hide_index=True, width="stretch")
        st.caption("Golden set: 15 SQL questions with reference queries, 19 document questions (3 deliberately unanswerable), "
                   "9 routing questions, 6 follow-ups. See `jarvis/eval/`.")

# ---------------- about ----------------
with tab_about:
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", color="#4f46e5", fontname="Helvetica"];
 q [label="Question"]; r [label="Router\\n(data / docs / both)"];
 s [label="Text-to-SQL agent\\nschema-aware prompt\\nSQL guard + self-correction"]; d [label="DuckDB\\n(read-only)"];
 h [label="Hybrid retrieval\\nBM25 + vectors (FAISS)\\nRRF fusion"]; g [label="Grounded answer\\ncitations validated"];
 y [label="Synthesis\\nnumbers from data,\\nreasons from docs"]; a [label="Answer + chart\\n+ SQL + sources"];
 m [label="Follow-up\\nrewriter"]; k [label="Governed metrics\\n(YAML)"]; c [label="Root-cause\\nanalysis"];
 q -> m -> r; k -> s; k -> c; r -> c -> y; r -> s -> d -> y; r -> h -> g -> y; y -> a }""")
    st.markdown("""
**What's inside**
- **Text-to-SQL agent:** the model sees the schema (types, example values, ranges) and returns structured output: SQL, a chart and its assumptions. Every query passes a **SQL guard** (one read-only SELECT, known tables only, no file or system functions, row limit). DuckDB external access is also disabled. Failed queries are sent back to the model with the error for **self-correction**.
- **RAG with citations:** page-aware chunking; **hybrid retrieval** (BM25 with stemming + Gemini embeddings in a FAISS index, fused with Reciprocal Rank Fusion). Answers must cite sources; invented citations are dropped, and uncited answers are refused.
- **Follow-up memory:** "what about Europe?" is rewritten into a full question from the last three turns before anything else runs. The app shows how it was understood.
- **Governed metrics:** official definitions live in one YAML file. They go into the SQL prompt when a question names the metric, so "churn rate" always means the same thing.
- **Root-cause analysis:** splits a change into exact segment contributions (rate and mix effects for ratios). Computed in SQL and pandas, not by the model.
- **MCP server:** the same tools work inside Claude Desktop, Cursor and other MCP clients: `python -m jarvis.mcp_server`.
- **Router:** sends each question to SQL, documents or both, and never to a source that isn't loaded.
- **Evaluation:** a golden set measures text-to-SQL execution accuracy, retrieval hit@k/MRR, answer and citation accuracy, correct refusals and routing. It runs in CI.
- **Auto insights:** works on any table, with no AI key needed: quality score, outliers, skew, correlations, charts and a PDF report.

**Stack:** Python · Streamlit · Google Gemini (structured output, embeddings) · DuckDB · sqlglot · FAISS · rank-bm25 · Plotly · pytest · GitHub Actions
""")
