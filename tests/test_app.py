"""UI tests: the app renders, and a full question flows through router -> SQL + RAG -> synthesis."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from jarvis.llm import FakeLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def click_why(at):
    next(b for b in at.button if "Why did churn rise" in b.label).click().run()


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
    assert len(at.tabs) == 6


def test_question_end_to_end_with_scripted_llm():
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["llm"] = FakeLLM(scripted)
    at.run()
    click_why(at)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Starter price rise" in text and "Customer churn rate, Q3 2026: 8.1%" in [m.value for m in at.metric]
    # no stray Streamlit "magic" output (e.g. a DeltaGenerator repr) in the conversation
    assert "DeltaGenerator" not in text and not [e for e in at.get("help")]


def test_follow_up_is_understood_in_context():
    def llm(purpose, prompt):
        if purpose == "rewrite":
            assert "Why did churn rise" in prompt and "What about Europe?" in prompt
            return {"question": "Why did churn rise in Europe in Q3 2026?"}
        return scripted(purpose, prompt)

    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["llm"] = FakeLLM(llm)
    at.run()
    click_why(at)
    at.chat_input[0].set_value("What about Europe?").run()
    assert not at.exception
    assert any("Understood as: Why did churn rise in Europe" in c.value for c in at.caption)


def test_root_cause_tab_works_without_ai():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert any("rose from 3.9% in Q2 2026 to 8.1% in Q3 2026" in s.value for s in at.success)
    box = next(s for s in at.selectbox if s.label == "Metric")
    for m in box.options:
        next(s for s in at.selectbox if s.label == "Metric").set_value(m).run()
        assert not at.exception
