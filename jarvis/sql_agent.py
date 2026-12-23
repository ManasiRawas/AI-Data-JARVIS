"""
Natural language -> SQL -> answer.

1. The model gets the schema (columns, types, example values, ranges) and returns a
   structured plan: SQL, a chart suggestion and its assumptions.
2. The SQL is validated by `guard_sql` and executed in DuckDB.
3. If validation or execution fails, the error goes back to the model for a corrected
   query (up to MAX_FIXES times). This self-correction loop fixes most first-try errors.
4. The answer is written ONLY from the returned rows, so numbers are never invented.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from .datastore import DataStore, UnsafeSQL
from .llm import BaseLLM

MAX_FIXES = 2

SYSTEM = """You are JARVIS, a careful senior data analyst. You write DuckDB SQL.
Rules:
- Use only the tables and columns in the schema. Never invent columns.
- One SELECT statement (CTEs allowed). Never modify data.
- Prefer clear aliases (e.g. churn_rate, total_revenue). Round ratios to 4 decimals and money to 2.
- For "rate" or "share" questions return the numerator, denominator and the ratio.
- For time trends group by a date_trunc period and order by it.
- If the question is ambiguous, pick the most reasonable business interpretation and state it in assumptions."""


class ChartSpec(BaseModel):
    type: Literal["bar", "line", "scatter", "pie", "none"] = "none"
    x: Optional[str] = None
    y: Optional[str] = None
    color: Optional[str] = None
    title: Optional[str] = None


class SQLPlan(BaseModel):
    sql: str = Field(description="One DuckDB SELECT statement")
    chart: ChartSpec = Field(default_factory=ChartSpec)
    assumptions: str = Field(default="", description="Interpretation choices, empty if none")


class DataAnswer(BaseModel):
    answer: str = Field(description="2-4 sentence answer using only numbers from the result")
    key_figure: str = Field(default="", description="The single most important number with its label, e.g. 'Q3 churn: 8.1%'")


@dataclass
class SQLResult:
    question: str
    sql: str = ""
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    chart: ChartSpec = field(default_factory=ChartSpec)
    answer: str = ""
    key_figure: str = ""
    assumptions: str = ""
    attempts: list[dict] = field(default_factory=list)
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def plan_prompt(question: str, schema: str, history: list[dict], definition: str = "") -> str:
    p = f"SCHEMA\n{schema}\n\n" + (f"{definition}\n" if definition else "") + f"QUESTION\n{question}\n"
    for h in history:
        p += f"\nYOUR PREVIOUS SQL\n{h['sql']}\nIT FAILED WITH\n{h['error']}\nWrite a corrected query.\n"
    return p


def answer_prompt(question: str, sql: str, df: pd.DataFrame, assumptions: str) -> str:
    shown = df.head(40)
    return (f"QUESTION\n{question}\n\nSQL USED\n{sql}\n\nASSUMPTIONS\n{assumptions or 'none'}\n\n"
            f"RESULT ({len(df)} rows{', first 40 shown' if len(df) > 40 else ''})\n{shown.to_csv(index=False)}\n"
            "Answer the question using only these results. Quote exact figures (format percentages and money "
            "nicely). If the result is empty, say no matching data was found.")


def ask_data(question: str, store: DataStore, llm: BaseLLM, definition: str = "") -> SQLResult:
    res = SQLResult(question)
    history: list[dict] = []
    for _ in range(MAX_FIXES + 1):
        plan = llm.json(plan_prompt(question, store.schema_prompt(), history, definition), SQLPlan, "sql_plan", SYSTEM)
        try:
            safe_sql, df = store.run(plan.sql)
        except (UnsafeSQL, Exception) as e:  # noqa: BLE001 - DuckDB errors are fed back to the model
            history.append({"sql": plan.sql, "error": str(e).split("\n")[0][:400]})
            res.attempts.append({"sql": plan.sql, "error": history[-1]["error"]})
            continue
        res.attempts.append({"sql": safe_sql, "error": ""})
        res.sql, res.df, res.chart, res.assumptions = safe_sql, df, plan.chart, plan.assumptions
        ans = llm.json(answer_prompt(question, safe_sql, df, plan.assumptions), DataAnswer, "sql_answer", SYSTEM)
        res.answer, res.key_figure = ans.answer, ans.key_figure
        return res
    res.error = f"I couldn't build a working query after {MAX_FIXES + 1} attempts. Last error: {history[-1]['error']}"
    return res
