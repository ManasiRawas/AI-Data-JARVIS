"""UI tests: the app renders, and a full question flows through router -> SQL + RAG -> synthesis."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from jarvis.llm import FakeLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def scripted(purpose, prompt):
    return {"route": {"route": "both", "reason": "needs numbers and reasons"},
            "sql_plan": {"sql": "SELECT region, count(*) AS churned FROM customers WHERE churn_date BETWEEN DATE '2026-07-01' "
                                "AND DATE '2026-09-30' GROUP BY region ORDER BY churned DESC",
                         "chart": {"type": "bar", "x": "region", "y": "churned"}},
            "sql_answer": {"answer": "North America lost the most customers in Q3.", "key_figure": "Q3 churned: 95"},
            "rag_answer": {"found": True, "answer": "The Starter price rose to $39 [S1].", "cited": ["S1"]},
            "synthesis": {"answer": "Churn rose in Q3; the board links it to the Starter price rise [S1]."}}[purpose]


def test_app_renders_without_ai_key():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5


def test_question_end_to_end_with_scripted_llm():
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["llm"] = FakeLLM(scripted)
    at.run()
    at.button[2].click().run()              # an example question
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Starter price rise" in text and "Q3 churned: 95" in [m.value for m in at.metric]
    # no stray Streamlit "magic" output (e.g. a DeltaGenerator repr) in the conversation
    assert "DeltaGenerator" not in text and not [e for e in at.get("help")]
