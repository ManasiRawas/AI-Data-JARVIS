"""
Evaluation harness.

    python -m ada.eval.run --offline     # retrieval metrics only (no API key needed)
    python -m ada.eval.run               # full: + SQL accuracy, answer quality, refusals, routing (needs GEMINI_API_KEY)

Writes ada/eval/results.json, which the app's Quality page displays. The GitHub
Action `eval.yml` runs the full evaluation on demand and commits the results.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..datastore import DataStore
from ..documents import DocIndex
from .golden import FOLLOW_UP_CASES, RAG_CASES, ROUTE_CASES, SQL_CASES

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).with_name("results.json")


def load_demo(llm=None):
    store = DataStore.from_files(sorted((ROOT / "data" / "demo").glob("*.csv")))
    index = DocIndex.from_files([(p.name, p.read_bytes()) for p in sorted((ROOT / "docs" / "demo").glob("*.pdf"))], llm)
    return store, index


def _values(df: pd.DataFrame) -> list:
    """Order- and name-insensitive fingerprint of a result: sorted rows of rounded values."""
    out = []
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, float):
                v = round(v, 1)
            elif hasattr(v, "isoformat"):
                v = str(v)[:10]
            vals.append(str(v))
        out.append(tuple(sorted(vals)))
    return sorted(out)


def results_match(got: pd.DataFrame, ref: pd.DataFrame) -> bool:
    if _values(got) == _values(ref):
        return True
    # accept extra columns (e.g. numerator + denominator + rate) if the reference columns are contained
    if len(got) == len(ref):
        ref_cols = [ref[c].round(1) if pd.api.types.is_float_dtype(ref[c]) else ref[c].astype(str) for c in ref.columns]
        got_cols = [got[c].round(1) if pd.api.types.is_float_dtype(got[c]) else got[c].astype(str) for c in got.columns]
        return all(any(sorted(map(str, r)) == sorted(map(str, g)) for g in got_cols) for r in ref_cols)
    return False


def eval_retrieval(index: DocIndex, k: int = 5) -> dict:
    out = {}
    cases = [c for c in RAG_CASES if c[1]]
    for method in ("keyword", "dense", "hybrid"):
        hits1 = hits3 = hitsk = 0
        rr = []
        for q, src, page, _ in cases:
            ranked = [c for c, _ in index.search(q, k, method)]
            pos = next((i for i, c in enumerate(ranked) if c.source == src and c.page == page), None)
            hits1 += pos == 0
            hits3 += pos is not None and pos < 3
            hitsk += pos is not None
            rr.append(0 if pos is None else 1 / (pos + 1))
        n = len(cases)
        out[method] = {"hit@1": round(hits1 / n, 3), "hit@3": round(hits3 / n, 3), f"hit@{k}": round(hitsk / n, 3),
                       "mrr": round(sum(rr) / n, 3)}
    return {"embeddings": index.mode, "questions": len(cases), "methods": out}


def norm(s: str) -> str:
    return re.sub(r"[\s,]", "", s.lower())


def eval_full(store, index, llm) -> dict:
    from ..memory import standalone
    from ..metrics import MetricStore
    from ..orchestrator import route
    from ..rag_agent import ask_docs
    from ..sql_agent import ask_data

    metrics = MetricStore.load(ROOT / "data" / "demo" / "metrics.yaml")
    sql_rows = []
    for q, ref in SQL_CASES:
        _, ref_df = store.run(ref)
        r = ask_data(q, store, llm, metrics.prompt(q))
        ok = r.ok and results_match(r.df, ref_df)
        sql_rows.append({"question": q, "correct": ok, "attempts": len(r.attempts), "sql": r.sql or r.error})
    rag_rows = []
    for q, src, page, facts in RAG_CASES:
        r = ask_docs(q, index, llm)
        if src is None:
            rag_rows.append({"question": q, "type": "unanswerable", "correct": not r.found, "answer": r.answer})
            continue
        has_facts = all(norm(f) in norm(r.answer) for f in facts)
        cited_right = any(c.source == src for _, c in r.citations)
        rag_rows.append({"question": q, "type": "answerable", "correct": r.found and has_facts,
                         "citation_correct": cited_right, "answer": r.answer})
    route_rows = []
    for q, expected in ROUTE_CASES:
        got = route(q, True, True, llm).route
        route_rows.append({"question": q, "expected": expected, "got": got, "correct": got == expected})
    follow_rows = []
    for prev, prev_answer, q, words in FOLLOW_UP_CASES:
        got = standalone(q, [(prev, prev_answer)], llm)
        follow_rows.append({"after": prev, "follow_up": q, "rewritten": got, "correct": all(w in got.lower() for w in words)})
    ans = [r for r in rag_rows if r["type"] == "answerable"]
    una = [r for r in rag_rows if r["type"] == "unanswerable"]
    calls = [c for c in llm.usage if c.ok]
    return {
        "sql": {"execution_accuracy": round(sum(r["correct"] for r in sql_rows) / len(sql_rows), 3),
                "first_try_rate": round(sum(r["correct"] and r["attempts"] == 1 for r in sql_rows) / len(sql_rows), 3),
                "cases": sql_rows},
        "rag": {"answer_accuracy": round(sum(r["correct"] for r in ans) / len(ans), 3),
                "citation_accuracy": round(sum(r["citation_correct"] for r in ans) / len(ans), 3),
                "refusal_accuracy": round(sum(r["correct"] for r in una) / len(una), 3), "cases": rag_rows},
        "routing": {"accuracy": round(sum(r["correct"] for r in route_rows) / len(route_rows), 3), "cases": route_rows},
        "follow_ups": {"accuracy": round(sum(r["correct"] for r in follow_rows) / len(follow_rows), 3), "cases": follow_rows},
        "cost": {"llm_calls": len(calls), "median_latency_s": round(statistics.median(c.seconds for c in calls), 2) if calls else None,
                 "input_tokens": sum(c.input_tokens for c in calls), "output_tokens": sum(c.output_tokens for c in calls)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    llm = None
    if not a.offline:
        from ..llm import get_llm

        llm = get_llm()
        if llm is None:
            raise SystemExit("GEMINI_API_KEY not set - run with --offline for retrieval metrics only.")
    t0 = time.time()
    store, index = load_demo(llm)
    prev = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "model": llm.name if llm else None, "retrieval": eval_retrieval(index)}
    if llm:
        res.update(eval_full(store, index, llm))
    else:  # keep the last full run's LLM metrics, refresh retrieval
        res.update({k: v for k, v in prev.items() if k in ("sql", "rag", "routing", "follow_ups", "cost", "model", "generated_at_full")})
        res["generated_at_full"] = prev.get("generated_at_full")
    if llm:
        res["generated_at_full"] = res["generated_at"]
    res["runtime_s"] = round(time.time() - t0, 1)
    RESULTS.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("sql", "rag", "routing", "follow_ups")}, indent=2, default=str))
    for k in ("sql", "rag", "routing", "follow_ups"):
        if k in res:
            print(k, {m: v for m, v in res[k].items() if m != "cases"})


if __name__ == "__main__":
    from ..llm import LLMUnavailable

    try:
        main()
    except LLMUnavailable as e:  # the service being down says nothing about ADA: keep the last results and say so
        print(f"::warning title=Evaluation skipped::{e} The results from the last full run are unchanged.")
