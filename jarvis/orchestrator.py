"""
Routes each question to the right tool and, for questions that need both, combines
the data answer and the document answer into one explanation.

  data    -> SQL agent over the loaded tables      ("How many customers churned in Q3?")
  docs    -> RAG over the loaded documents          ("What is our refund policy?")
  both    -> both, then a synthesis step            ("Why did churn rise in Q3, and does the data back it up?")
  general -> short reply without tools (greetings, "what can you do?")

Before routing, a follow-up is rewritten into a standalone question (memory.py). When a "why" question names a
governed metric and a period, the root-cause analysis (drivers.py) adds which segments moved it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .datastore import DataStore
from .documents import DocIndex
from .drivers import DriverResult, from_question
from .llm import BaseLLM, Call
from .memory import standalone
from .metrics import MetricStore
from .rag_agent import RAGResult, ask_docs
from .sql_agent import SQLResult, ask_data

Route = Literal["data", "docs", "both", "general"]


class RouteDecision(BaseModel):
    route: Route
    reason: str = Field(default="", description="One short sentence")


class Synthesis(BaseModel):
    answer: str = Field(description="3-6 sentences combining the data findings and the documents, with [S#] citations")


@dataclass
class Answer:
    question: str
    route: Route
    reason: str = ""
    text: str = ""
    sql: Optional[SQLResult] = None
    rag: Optional[RAGResult] = None
    drivers: Optional[DriverResult] = None
    asked: str = ""                                    # what the user typed, if it was rewritten
    trace: list[Call] = field(default_factory=list)    # model calls behind this answer


ROUTER_SYSTEM = """Classify the user's question for a data assistant.
data: answerable by querying the tables (counts, sums, trends, comparisons, rankings).
docs: answerable from the documents (policies, definitions, plans, reasons stated in reports).
both: needs numbers from the tables AND context from the documents (e.g. 'why', 'does the data confirm', 'against target').
general: greetings or questions about the assistant itself."""

DOC_WORDS = re.compile(r"\b(policy|policies|refund|definition|define|defined|handbook|report says|according to|sla|target|"
                       r"procedure|process|who (handles|owns)|escalat|rule|allowed|security|retention|gdpr|playbook)\b", re.I)
DATA_WORDS = re.compile(r"\b(how many|count|number of|total|sum|average|avg|mean|median|trend|by (month|quarter|region|plan)|"
                        r"top \d*|highest|lowest|rate|revenue|mrr|per |compare|growth|share)\b", re.I)
WHY = re.compile(r"\b(why|explain|causes?|caused|drivers?|driving|drove|reasons?|confirm|back (it|this) up)\b", re.I)


def heuristic_route(q: str, has_data: bool, has_docs: bool) -> Route:
    d, k, w = bool(DATA_WORDS.search(q)), bool(DOC_WORDS.search(q)), bool(WHY.search(q))
    if has_data and has_docs and (w or (d and k)):
        return "both"
    if has_docs and k and not d:
        return "docs"
    if has_data and (d or not has_docs):
        return "data"
    if has_docs:
        return "docs"
    return "general"


def route(q: str, has_data: bool, has_docs: bool, llm: BaseLLM | None) -> RouteDecision:
    if llm is None:
        return RouteDecision(route=heuristic_route(q, has_data, has_docs), reason="keyword router (no AI key)")
    avail = f"Available: tables={'yes' if has_data else 'no'}, documents={'yes' if has_docs else 'no'}."
    d = llm.json(f"{avail}\nQUESTION: {q}", RouteDecision, "route", ROUTER_SYSTEM)
    # never route to a source that isn't loaded
    if d.route in ("data", "both") and not has_data:
        d.route = "docs" if has_docs else "general"
    if d.route in ("docs", "both") and not has_docs:
        d.route = "data" if has_data else "general"
    return d


def governed_result(q: str, d: DriverResult) -> SQLResult:
    """The root-cause table in the same shape as a model-written query, so the app shows its SQL and rows too."""
    dims = d.split_by.split(" × ")
    return SQLResult(q, sql=" ".join(d.metric.query(dims, d.after.start, d.after.end).split()), df=d.table.round(4), answer=d.headline(),
                     key_figure=f"{d.metric.label}, {d.after.label}: {d.metric.show(d.value_after)}",
                     assumptions=f"Official definition: {d.metric.definition} The query is shown for {d.after.label}; the same one ran for {d.before.label}.")


def split_citations(text: str) -> str:
    """[S1, S3] -> [S1][S3], so every citation is recognised."""
    return re.sub(r"\[(S\d+(?:\s*,\s*S\d+)+)\]", lambda m: "".join(f"[{x.strip()}]" for x in m[1].split(",")), text)


def answer(q: str, store: Optional[DataStore], index: Optional[DocIndex], llm: BaseLLM, history: list[tuple[str, str]] = (),
           metrics: Optional[MetricStore] = None) -> Answer:
    first = len(llm.usage)
    full = standalone(q, list(history), llm)
    out = _answer(full, store, index, llm, metrics or MetricStore())
    out.asked = q if full != q else ""
    out.trace = llm.usage[first:]
    return out


def _answer(q: str, store: Optional[DataStore], index: Optional[DocIndex], llm: BaseLLM, metrics: MetricStore) -> Answer:
    has_data = bool(store and store.tables)
    has_docs = bool(index and index.chunks)
    dec = route(q, has_data, has_docs, llm)
    out = Answer(q, dec.route, dec.reason)
    if dec.route == "general":
        out.text = llm.text(
            f"The user said: {q}\nYou are JARVIS, an AI data analyst. You can query the loaded tables with SQL and "
            f"answer from the loaded documents with citations. Tables loaded: {', '.join(store.tables) if has_data else 'none'}. "
            f"Documents loaded: {len(set(c.source for c in index.chunks)) if has_docs else 0}. Reply briefly and suggest 2 example questions.",
            "general")
        return out
    if dec.route in ("data", "both"):
        if metrics and WHY.search(q):
            out.drivers = from_question(q, store, metrics)
        # an exact calculation beats model-written SQL, so the model is asked for SQL only when there is none
        out.sql = governed_result(q, out.drivers) if out.drivers else ask_data(q, store, llm, metrics.prompt(q))
    if dec.route in ("docs", "both"):
        out.rag = ask_docs(q, index, llm)
    if dec.route == "data":
        out.text = out.sql.answer if out.sql.ok else out.sql.error
    elif dec.route == "docs":
        out.text = out.rag.answer
    else:
        data_part = out.sql.answer if out.sql.ok else f"(data query failed: {out.sql.error})"
        if out.drivers:
            data_part = ("(JARVIS computed this from the tables, figures are exact. It is NOT in the documents: introduce these figures "
                         f"with \"the data shows\" and never put a [S#] citation on them)\n{out.drivers.full_facts()}")
        doc_part = "\n".join(f"[{sid}] {c.cite}: {c.text}" for sid, c, _ in out.rag.sources)
        syn = llm.json(
            f"QUESTION\n{q}\n\nDATA FINDINGS (from SQL on the tables)\n{data_part}\n\nDOCUMENT SOURCES\n{doc_part}\n\n"
            "Write one answer that uses the data findings for the numbers and the documents for context and reasons. "
            "Say clearly where the data confirms or contradicts the documents. Cite documents as [S#].",
            Synthesis, "synthesis",
            "You are JARVIS, a senior analyst. Never invent numbers: use only the data findings and the sources.")
        out.text = split_citations(syn.answer)
        # the sources panel must list exactly what the final text cites
        valid = {sid for sid, _, _ in out.rag.sources}
        cited = [c for c in dict.fromkeys(re.findall(r"\[(S\d+)\]", out.text)) if c in valid]
        out.rag.cited = cited or out.rag.cited
    return out
