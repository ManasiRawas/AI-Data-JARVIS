"""Follow-ups, governed metrics, root-cause analysis and the MCP server."""
import asyncio
from datetime import date

import pandas as pd
import pytest

from jarvis.datastore import DataStore
from jarvis.drivers import decompose, explain, from_question
from jarvis.eval.run import ROOT, load_demo
from jarvis.llm import FakeLLM
from jarvis.memory import is_follow_up, standalone
from jarvis.metrics import MetricStore, find_periods, month, quarter
from jarvis.orchestrator import answer


@pytest.fixture(scope="module")
def demo():
    return load_demo()


@pytest.fixture(scope="module")
def metrics():
    return MetricStore.load(ROOT / "data" / "demo" / "metrics.yaml")


# ---------- follow-ups
@pytest.mark.parametrize("q,expected", [("What about Europe?", True), ("and by plan?", True), ("Why is that?", True), ("Split it by region", True),
                                        ("How many customers churned in Q3 2026 per plan?", False), ("What is the refund policy for annual plans?", False),
                                        ("Does that apply to annual plans?", True), ("Are we meeting it in APAC?", True), ("Now split it by category", True), ("Only for Europe", True),
                                        ("Among STEM graduates, compare the typical experience of those at funded startups with the public sector", False),
                                        ("How many customers that churned were on the Starter plan?", False)])
def test_follow_up_detection(q, expected):
    assert is_follow_up(q) is expected


def test_no_model_call_without_history():
    llm = FakeLLM(lambda *a: 1 / 0)
    assert standalone("What about Europe?", [], llm) == "What about Europe?" and not llm.usage
    assert standalone("How many customers churned in Q3 2026 per plan?", [("a", "b")], llm).startswith("How many") and not llm.usage


def test_empty_rewrite_falls_back_to_the_original():
    assert standalone("and by plan?", [("a", "b")], FakeLLM(lambda *a: {"question": " "})) == "and by plan?"


# ---------- periods and metrics
def test_periods():
    assert find_periods("Compare Q2 with Q3 2026", 2026) == [quarter(2026, 2), quarter(2026, 3)]
    assert find_periods("revenue in September 2026 and August", 2026) == [month(2026, 9), month(2026, 8)]
    assert find_periods("why may I ask, and what will march on", 2026) == []
    assert quarter(2026, 1).previous() == quarter(2025, 4) and month(2026, 1).previous() == month(2025, 12)
    assert quarter(2026, 1).end == date(2026, 3, 31)


def test_metric_lookup_prefers_the_longest_name(metrics):
    assert metrics.find("Why did customer satisfaction drop?").name == "csat"
    assert metrics.find("How many support tickets?").name == "support_tickets"
    assert metrics.find("Who is the CEO?") is None and metrics.prompt("Who is the CEO?") == ""


def test_metric_matches_the_board_report(demo, metrics):
    m, q2, q3 = metrics.metrics["churn_rate"], quarter(2026, 2), quarter(2026, 3)
    assert m.value(demo[0], q3.start, q3.end) == pytest.approx(84 / 1032)
    assert round(m.value(demo[0], q2.start, q2.end), 3) == 0.039


def test_unknown_dimension_is_refused(demo, metrics):
    with pytest.raises(ValueError, match="cannot be split"):
        metrics.metrics["revenue"].segments(demo[0], ["1); DROP TABLE x --"], date(2026, 1, 1), date(2026, 2, 1))


# ---------- root cause
@pytest.mark.parametrize("name", ["churn_rate", "revenue", "support_tickets", "csat"])
def test_contributions_add_up_exactly_for_every_split(demo, metrics, name):
    d = explain(demo[0], metrics.metrics[name], quarter(2026, 2), quarter(2026, 3))
    for t in d.all_splits.values():
        assert t.contribution.sum() == pytest.approx(d.change, rel=1e-6)
        assert t.share_of_change.sum() == pytest.approx(1)


def test_mix_shift_is_separated_from_rate_change(metrics):
    a = pd.DataFrame({"seg": ["x", "y"], "num": [10.0, 50.0], "den": [100.0, 100.0]})
    b = pd.DataFrame({"seg": ["x", "y"], "num": [5.0, 75.0], "den": [50.0, 150.0]})           # same rates, more customers in the worse segment
    t = decompose(metrics.metrics["churn_rate"], a, b)
    assert t.rate_effect.abs().max() < 1e-12 and t.mix_effect.sum() == pytest.approx(0.4 - 0.3)


def test_planted_cause_is_found():
    rows = [(f"c{i}", ["A", "B"][i % 2], ["north", "south"][i // 2 % 2], "2025-01-01", "2026-08-15" if i % 2 == 0 and i // 2 % 2 == 0 and i < 60 else None) for i in range(200)]
    s = DataStore()
    s.add("customers", pd.DataFrame(rows, columns=["customer_id", "plan", "region", "signup_date", "churn_date"]).assign(industry="x"))
    m = MetricStore.load(ROOT / "data" / "demo" / "metrics.yaml").metrics["churn_rate"]
    d = explain(s, m, quarter(2026, 2), quarter(2026, 3))
    assert d.table.iloc[0].segment == "A · north" and d.table.iloc[0].share_of_change == pytest.approx(1)


def test_question_without_period_or_metric_is_left_alone(demo, metrics):
    assert from_question("Why did churn rise?", demo[0], metrics) is None
    assert from_question("Why did the CEO resign in Q3 2026?", demo[0], metrics) is None


def test_why_question_uses_the_exact_calculation_not_model_sql(demo, metrics):
    seen = {}

    def llm(purpose, prompt):
        seen[purpose] = prompt
        return {"route": {"route": "both"}, "rag_answer": {"found": True, "answer": "Price [S1].", "cited": ["S1"]},
                "synthesis": {"answer": "The data shows APAC. Price and staffing [S1, S2]."}}[purpose]          # a call for SQL would raise KeyError

    a = answer("Why did churn rise in Q3 2026?", *demo, FakeLLM(llm), metrics=metrics)
    assert [c.purpose for c in a.trace] == ["route", "rag_answer", "synthesis"]
    syn = seen["synthesis"]
    assert "NOT in the documents" in syn and "APAC: 3.1% -> 16.7%" in syn and "Split by plan" in syn
    assert a.sql.ok and "FILTER" in a.sql.sql and "SELECT" in a.sql.sql and len(a.sql.df) == 4
    assert "[S1][S2]" in a.text and a.rag.cited == ["S1", "S2"]


def test_other_metric_questions_get_the_official_definition(demo, metrics):
    seen = {}

    def llm(purpose, prompt):
        seen[purpose] = prompt
        return {"route": {"route": "data"}, "sql_plan": {"sql": "SELECT count(*) AS n FROM customers"}, "sql_answer": {"answer": "x"}}[purpose]

    answer("What was the churn rate in Q3 2026?", *demo, FakeLLM(llm), metrics=metrics)
    assert "OFFICIAL METRIC DEFINITION" in seen["sql_plan"]


# ---------- MCP
def test_mcp_tools_over_the_real_protocol():
    pytest.importorskip("mcp")
    from mcp import Client

    from jarvis.mcp_server import server

    async def go():
        async with Client(server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            call = lambda n, **a: c.call_tool(n, a)
            return tools, [(await r).content[0].text for r in (call("run_sql", sql="SELECT count(*) AS n FROM customers"), call("run_sql", sql="DROP TABLE customers"),
                                                              call("explain_change", metric="churn_rate", before="Q2 2026", after="Q3 2026"),
                                                              call("search_documents", query="refund policy", results=2), call("explain_change", metric="nps", before="Q2 2026", after="Q3 2026"))]

    tools, (n, blocked, why, found, unknown) = asyncio.run(go())
    assert tools == {"list_tables", "run_sql", "search_documents", "list_metrics", "explain_change"}
    assert "1400" in n and blocked.startswith("Blocked") and "APAC" in why and "Refund" in found and "Unknown metric" in unknown
