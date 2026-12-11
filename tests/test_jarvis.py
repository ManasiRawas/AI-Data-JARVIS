import re
from pathlib import Path

import pandas as pd
import pytest

from jarvis.datastore import DataStore, UnsafeSQL, guard_sql
from jarvis.documents import Chunk, DocIndex, chunk_pages, tokenize
from jarvis.eval.run import load_demo, results_match
from jarvis.llm import FakeLLM
from jarvis.orchestrator import answer, heuristic_route
from jarvis.profiling import profile
from jarvis.rag_agent import ask_docs
from jarvis.report import chart_for, pdf_report
from jarvis.sql_agent import ChartSpec, ask_data

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo():
    return load_demo()


# ---------- SQL guard ----------
@pytest.mark.parametrize("sql", [
    "DROP TABLE customers", "DELETE FROM customers", "SELECT 1; SELECT 2", "SELECT * FROM read_csv('/etc/passwd')",
    "COPY customers TO 'out.csv'", "ATTACH 'x.db'", "PRAGMA version", "SELECT getenv('HOME')", "SELECT * FROM secrets",
    "INSTALL httpfs", "SET enable_external_access = true",
])
def test_guard_blocks_unsafe_sql(sql):
    with pytest.raises(UnsafeSQL):
        guard_sql(sql, {"customers"})


def test_guard_allows_select_and_adds_limit():
    out = guard_sql("WITH x AS (SELECT * FROM customers) SELECT count(*) FROM x", {"customers"})
    assert out.upper().endswith("LIMIT 1000")


def test_external_access_disabled_at_engine_level(demo):
    store, _ = demo
    with pytest.raises(Exception):
        store.con.execute(f"SELECT * FROM read_csv('{ROOT / 'data/demo/customers.csv'}')")


def test_dates_are_parsed(demo):
    store, _ = demo
    assert pd.api.types.is_datetime64_any_dtype(store.tables["customers"]["churn_date"])


# ---------- SQL agent self-correction ----------
def test_sql_agent_recovers_from_a_bad_query(demo):
    store, _ = demo
    calls = {"n": 0}

    def responder(purpose, prompt):
        if purpose == "sql_plan":
            calls["n"] += 1
            if calls["n"] == 1:
                return {"sql": "SELECT count(*) FROM customer", "chart": {"type": "none"}}
            assert "IT FAILED WITH" in prompt          # the error is fed back to the model
            return {"sql": "SELECT count(*) AS n FROM customers WHERE status = 'churned'", "chart": {"type": "none"}}
        return {"answer": "294 customers have churned.", "key_figure": "Churned: 294"}

    r = ask_data("How many customers churned?", store, FakeLLM(responder))
    assert r.ok and int(r.df.iloc[0, 0]) == 294 and len(r.attempts) == 2


def test_sql_agent_gives_up_safely(demo):
    store, _ = demo
    r = ask_data("x", store, FakeLLM(lambda p, _: {"sql": "DROP TABLE customers"} if p == "sql_plan" else {"answer": ""}))
    assert not r.ok and "couldn't build" in r.error
    assert "customers" in store.tables and len(store.tables["customers"]) == 1400


# ---------- RAG ----------
def test_chunks_keep_pages():
    chunks = chunk_pages([(1, "alpha " * 200), (2, "beta " * 50)], "doc.pdf")
    assert {c.page for c in chunks} == {1, 2} and all(c.source == "doc.pdf" for c in chunks)


def test_tokenize_stems_and_keeps_codes():
    t = tokenize("How quickly are P1 tickets resolved for $39?")
    assert "p1" in t and "$39" in t and "how" not in t and "ticket" in t


def test_hybrid_retrieval_finds_policy_page(demo):
    _, index = demo
    top = [c.cite for c, _ in index.search("How long is customer data kept after cancellation?", 3)]
    assert any("Security_and_Data_Policy.pdf, p.1" in c for c in top)


def test_rag_drops_invented_citations(demo):
    _, index = demo
    llm = FakeLLM(lambda p, _: {"found": True, "answer": "Data is kept 90 days [S1][S9].", "cited": ["S1", "S9"]})
    r = ask_docs("How long is data kept after cancellation?", index, llm)
    assert r.cited == ["S1"] and r.found


def test_rag_refuses_without_valid_citation(demo):
    _, index = demo
    llm = FakeLLM(lambda p, _: {"found": True, "answer": "The CEO is Jane.", "cited": ["S42"]})
    r = ask_docs("Who is the CEO?", index, llm)
    assert not r.found and "couldn't verify" in r.answer


def test_prompt_wraps_sources_as_data(demo):
    _, index = demo
    llm = FakeLLM(lambda p, _: {"found": False, "answer": "Not in the documents.", "cited": []})
    ask_docs("refund policy", index, llm)
    purpose, prompt = llm.prompts[-1]
    assert purpose == "rag_answer" and '<source id="S1"' in prompt


# ---------- routing + orchestration ----------
@pytest.mark.parametrize("q,expected", [
    ("How many customers churned in Q3?", "data"), ("What is our refund policy?", "docs"),
    ("Why did churn rise and does the data back it up?", "both"),
])
def test_heuristic_router(q, expected):
    assert heuristic_route(q, True, True) == expected


def test_both_route_combines_data_and_docs(demo):
    store, index = demo

    def responder(purpose, prompt):
        return {"route": {"route": "both", "reason": "needs numbers and reasons"},
                "sql_plan": {"sql": "SELECT quarter(churn_date) q, count(*) n FROM customers WHERE year(churn_date)=2026 GROUP BY 1 ORDER BY 1",
                             "chart": {"type": "bar", "x": "q", "y": "n"}},
                "sql_answer": {"answer": "Churn rose from 39 in Q2 to 95 in Q3.", "key_figure": "Q3: 95"},
                "rag_answer": {"found": True, "answer": "The price rose to $39 [S1].", "cited": ["S1"]},
                "synthesis": {"answer": "Churned customers rose from 39 to 95; the board links this to the Starter price rise [S1]."},
                }[purpose]

    a = answer("Why did churn rise in Q3?", store, index, FakeLLM(responder))
    assert a.route == "both" and a.sql.ok and a.rag.found and "95" in a.text
    assert [sid for sid, _ in a.rag.citations] == ["S1"]          # panel matches the final text


def test_router_never_picks_missing_source(demo):
    store, _ = demo
    a = answer("What is the refund policy?", store, DocIndex([]), FakeLLM(lambda p, _: {
        "route": {"route": "docs"},
        "sql_plan": {"sql": "SELECT 1 AS x"}, "sql_answer": {"answer": "n/a"}}[p]))
    assert a.route == "data"


# ---------- profiling, charts, report, eval helpers ----------
def test_profile_flags_quality_issues():
    df = pd.DataFrame({"a": [1, 1, 1, 1000] * 10, "b": ["x"] * 40, "c": [None] * 30 + [1] * 10})
    p = profile("t", df)
    assert any("single value" in i for i in p.issues) and any("missing" in i for i in p.issues) and p.quality_score < 100


def test_chart_ignores_hallucinated_columns():
    df = pd.DataFrame({"region": ["A", "B"], "n": [1, 2]})
    assert chart_for(df, ChartSpec(type="bar", x="does_not_exist", y="n")) is not None


def test_pdf_report_builds(demo):
    store, _ = demo
    pdf = pdf_report([profile(n, d) for n, d in store.tables.items()], "Summary line")
    assert pdf[:4] == b"%PDF"


def test_results_match_ignores_names_and_order():
    a = pd.DataFrame({"plan": ["A", "B"], "n": [1, 2]})
    b = pd.DataFrame({"x": [2, 1], "y": ["B", "A"]})
    assert results_match(a, b)
    assert not results_match(a, pd.DataFrame({"x": [3, 1], "y": ["B", "A"]}))


def test_sources_panel_follows_synthesis_citations(demo):
    store, index = demo
    r = {"route": {"route": "both"}, "sql_plan": {"sql": "SELECT 1 AS x"}, "sql_answer": {"answer": "x is 1"},
         "rag_answer": {"found": True, "answer": "a [S1]", "cited": ["S1"]},
         "synthesis": {"answer": "Combined view [S2] and [S3], plus an invented [S99]."}}
    a = answer("why?", store, index, FakeLLM(lambda p, _: r[p]))
    assert [sid for sid, _ in a.rag.citations] == ["S2", "S3"]


# ---------- rate-limit handling ----------
def test_gemini_waits_and_retries_on_429(monkeypatch):
    import jarvis.llm as L

    class Err(Exception):
        code = 429

    class Resp:
        text, parsed, usage_metadata = "ok", None, None

    calls = {"n": 0}

    class Models:
        def generate_content(self, **kw):
            calls["n"] += 1
            if calls["n"] <= 2:                     # both models rate-limited on the first pass
                raise Err("Please retry in 1.5s.")
            return Resp()

    g = L.GeminiLLM.__new__(L.GeminiLLM)
    L.BaseLLM.__init__(g)
    g._client = type("C", (), {"models": Models()})()
    g._types = type("T", (), {"GenerateContentConfig": lambda **kw: kw})
    g.models, g.gen_limit = ["m1", "m2"], L.RateLimiter(0)
    slept = []
    monkeypatch.setattr(L.time, "sleep", lambda s: slept.append(s))
    assert g.text("hi", "t") == "ok" and slept == [2.5]
