"""UI tests: every view renders for every dataset, without AI, and with a scripted model where AI is used."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from jarvis.llm import FakeLLM, LLMUnavailable

APP = str(Path(__file__).resolve().parents[1] / "app.py")
HR, ORDERS, COMPANY = "Data scientists changing jobs (HR)", "Online orders, straight from a messy export", "Nimbus, a software company (3 tables and 6 PDFs)"


def start(source=HR, view="Briefing", llm=None):
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["llm"] = llm
    at.session_state["source"] = source
    at.session_state["view"] = view
    return at.run()


def words(at):
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def ask(at, q):
    at.chat_input[0].set_value(q).run()
    assert not at.exception, at.exception
    return words(at)


@pytest.mark.parametrize("source", [HR, ORDERS, COMPANY])
def test_every_view_renders_without_ai(source):
    at = start(source)
    views = ["Briefing", "Clean", "Explore", "Ask", "Predict", "Hand over", "Under the hood"] + (["Root cause"] if source == COMPANY else [])
    for v in views:
        at.session_state["view"] = v
        at.run()
        assert not at.exception, (v, at.exception)
        assert "DeltaGenerator" not in words(at) and not at.get("help")


def test_briefing_says_what_matters():
    t = words(start())
    assert "19,158" in t and "city development index" in t and "against 25% overall" in t
    assert "Safe to ignore:</b> training hours" in t
    t = words(start(ORDERS))
    assert "jumped to 26% in November 2026" in t and "delivery days 7 to 21" in t


def test_rejecting_a_fix_changes_everything_after_it():
    at = start(view="Clean")
    fix = next(t for t in at.toggle if "experience into a number" in t.label)
    fix.set_value(False).run()
    assert not at.exception
    assert "13 of 14" in [m.value for m in at.metric]
    next(b for b in at.button if b.label == "Undo everything").click().run()
    assert not at.exception and "6 of 14" in [m.value for m in at.metric]
    for v in ("Briefing", "Predict", "Hand over"):
        at.session_state["view"] = v
        at.run()
        assert not at.exception


def test_questions_answered_without_ai():
    at = start(view="Ask")
    t = ask(at, "Which company size has the highest share looking to change jobs?")
    assert "**Unknown** has the highest share" in t and "No AI was used" in t
    assert "I could not work that one out" in ask(at, "zebra quantum lasagne")
    assert "biggest differences" in ask(at, "What drives people to change jobs?")


def test_short_but_complete_question_is_not_a_follow_up():
    def no_ai(*a):
        raise AssertionError("AI should not be needed")

    at = start(view="Ask", llm=FakeLLM(no_ai))
    ask(at, "Average training hours by education level")
    assert "average experience by gender" in ask(at, "Average experience by gender")


def test_company_questions_survive_an_ai_outage():
    def down(purpose, prompt):
        raise LLMUnavailable("busy")

    at = start(COMPANY, "Ask", FakeLLM(down))
    t = ask(at, "Why did churn rise in Q3 2026?")
    assert "rose from 3.9% in Q2 2026 to 8.1% in Q3 2026" in t
    assert "closest passages" in ask(at, "What is the refund policy?")


def scripted(purpose, prompt):
    return {"route": {"route": "both", "reason": "needs numbers and reasons"},
            "sql_plan": {"sql": "SELECT region, count(*) AS n FROM customers GROUP BY region", "chart": {"type": "bar", "x": "region", "y": "n"}},
            "sql_answer": {"answer": "North America lost the most.", "key_figure": ""},
            "rag_answer": {"found": True, "answer": "The Starter price rose to $39 [S1].", "cited": ["S1"]},
            "synthesis": {"answer": "Churn rose in Q3; the board links it to the Starter price rise [S1]."}}[purpose]


def test_ai_answer_uses_the_governed_number():
    at = start(COMPANY, "Ask", FakeLLM(scripted))
    t = ask(at, "Why did churn rise in Q3 2026, and does the data back up the board report?")
    assert "Starter price rise" in t and "Customer churn rate, Q3 2026: 8.1%" in [m.value for m in at.metric]


def test_follow_up_is_understood_in_context():
    def llm(purpose, prompt):
        if purpose == "rewrite":
            assert "Why did churn rise" in prompt and "What about Europe?" in prompt
            return {"question": "Why did churn rise in Europe in Q3 2026?"}
        return scripted(purpose, prompt)

    at = start(COMPANY, "Ask", FakeLLM(llm))
    ask(at, "Why did churn rise in Q3 2026, and does the data back up the board report?")
    assert "Understood as: Why did churn rise in Europe" in ask(at, "What about Europe?")


def test_root_cause_works_for_every_metric():
    at = start(COMPANY, "Root cause")
    assert any("rose from 3.9% in Q2 2026 to 8.1% in Q3 2026" in s.value for s in at.success)
    for m in next(s for s in at.selectbox if s.label == "Metric").options:
        next(s for s in at.selectbox if s.label == "Metric").set_value(m).run()
        assert not at.exception
