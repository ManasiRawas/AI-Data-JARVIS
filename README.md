# JARVIS · AI Data Analyst

**Ask questions about your data and your documents in plain English.** JARVIS writes and runs SQL on your tables, answers from your PDFs with page citations, and combines the two when a question needs both, such as *"Why did churn rise in Q3, and does the data back up the board report?"*. Every answer shows its working: the SQL, the result, a chart and the exact source passages.

**▶ Live app:** https://ai-data-jarvis-ew4nkkyz7e2bgj9iwxysh4.streamlit.app · Built by [Manasi Rawas](https://linkedin.com/in/manasi-rawas-analytics)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?logo=googlegemini&logoColor=white) ![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black) ![FAISS](https://img.shields.io/badge/FAISS-0467DF) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![CI](https://github.com/ManasiRawas/AI-Data-JARVIS/actions/workflows/ci.yml/badge.svg)

| Live answer: data + documents, with the SQL result checked against the board report | Auto insights on any table |
|---|---|
| ![answer](docs/screenshots/answer.png) | ![insights](docs/screenshots/insights.png) |

## What it does

| Capability | How it works |
|---|---|
| **Text-to-SQL** | The model gets a schema summary (types, example values, ranges) and returns structured output: SQL, a chart and its assumptions. The query runs in DuckDB and the answer is written **only from the returned rows**, so numbers are never invented. |
| **Safe SQL by design** | Every model-written query passes a **SQL guard** built on sqlglot: exactly one read-only `SELECT`, known tables only, no file/system functions (`read_csv`, `getenv`, ...), no `COPY`/`ATTACH`/`PRAGMA`, plus an automatic row limit. DuckDB external access is also disabled at engine level. |
| **Self-correction** | If a query fails, the error goes back to the model, which writes a corrected query (up to 2 retries). The app shows the failed attempts. |
| **RAG with citations** | PDFs, DOCX, TXT and Markdown are split into page-aware chunks. **Hybrid retrieval** combines BM25 (with stemming) and vector search (Gemini embeddings in a FAISS index), fused with **Reciprocal Rank Fusion**. Answers must cite sources: invented citation ids are dropped, and uncited answers are refused. Retrieved text is wrapped as data, a basic prompt-injection defence. |
| **Follow-up questions** | "What about Europe?" is rewritten into a full question from the last three turns, before routing. SQL, retrieval and caching then work on a standalone question. The app shows how the question was understood. A model call is spent only when a question looks like a follow-up. |
| **Governed metrics** | Official definitions live in `data/demo/metrics.yaml`. When a question names a metric, its definition goes into the SQL prompt, so "churn rate" means the same thing in every answer. |
| **Root-cause analysis** | "Why did churn rise in Q3?" triggers an exact split of the change by every dimension and pair of dimensions, with rate and mix effects separated for ratios. It is arithmetic, so the parts add up to the real change, and the model is not asked for SQL. The documents then supply the reason. Works without an AI key. |
| **MCP server** | `python -m jarvis.mcp_server` exposes five read-only tools to Claude Desktop, Cursor and other MCP clients, behind the same SQL guard. |
| **Router** | Sends each question to SQL, documents, both, or a general reply, and never to a source that isn't loaded. "Both" answers take the numbers from the data and the reasons from the documents, and say where they agree or conflict. |
| **Auto insights** | Works on any table with no AI key: data-quality score, missing values, duplicates, outliers, skew, correlations, automatic charts, an AI executive summary and a **PDF report**. |
| **Evaluation** | A golden test set measures text-to-SQL **execution accuracy**, retrieval **hit@k / MRR**, answer and **citation accuracy**, **correct refusals** on unanswerable questions, and routing accuracy. It runs in GitHub Actions and is shown on the app's Quality page. |
| **Guardrails for a public demo** | Per-session question limit, a cache for repeated demo questions, a model fallback chain on rate limits, and a usage log (model, latency, tokens). |

## Architecture

```mermaid
flowchart LR
  Q[Question] --> M[Follow-up rewriter] --> R{Router}
  K[Governed metrics<br/>YAML] --> S
  K --> C[Root-cause analysis<br/>exact contributions]
  R -->|why + metric + period| C --> Y
  R -->|data| S[Text-to-SQL agent<br/>schema prompt · structured output]
  S --> G[SQL guard<br/>sqlglot] --> D[(DuckDB<br/>read-only)]
  D -- error --> S
  R -->|docs| H[Hybrid retrieval<br/>BM25 + FAISS vectors · RRF]
  H --> A[Grounded answer<br/>validated citations]
  R -->|both| S & H
  D --> Y[Synthesis<br/>numbers from data · reasons from docs]
  A --> Y --> O[Answer + chart + SQL + sources]
```

## Demo workspace

The app opens on **Nimbus Analytics**, a fictional B2B SaaS company built for this project (`jarvis/demo/build_demo.py`):
- **Tables:** `customers` (1,400), `invoices` (16,912), `support_tickets` (7,523)
- **Documents (6 PDFs):** metrics handbook, pricing and refund policy, customer success playbook, security and data policy, Q2 and Q3 2026 board reports

The board reports' numbers are computed from the generated data, so the documents and the tables tell one consistent story: after a Starter price rise and an APAC support staffing gap, churn doubled in Q3. That's what makes "data + documents" questions meaningful. Switch to **My own files** in the sidebar to upload your own CSV/Excel/Parquet tables and PDF/DOCX/TXT documents.

## Evaluation

Measured on the live model (`gemini-3.5-flash-lite`, free tier) by the `LLM evaluation` workflow; full per-question results are in `jarvis/eval/results.json` and on the app's **Quality** page.

| Metric | Result |
|---|---|
| Text-to-SQL execution accuracy | **93%** (14/15; the one miss returned the right counts keyed by quarter start date instead of quarter number, and is still graded as a miss) |
| RAG answer accuracy | **100%** of answerable document questions contain the expected facts |
| Citation accuracy | **100%** cite the correct document |
| Correct refusals | **100%** of deliberately unanswerable questions get "not in the documents" instead of a guess |
| Routing accuracy | **100%** (data / documents / both / general) |
| Retrieval hit@1 / MRR (hybrid, Gemini embeddings) | **100% / 1.00** (dense alone: 94% / 0.97) |
| Cost of a full run | 78 model calls, ~33k input tokens, median 0.6 s per call |

Golden set: 15 SQL questions with reference queries, 19 document questions (3 deliberately unanswerable), 9 routing questions (`jarvis/eval/golden.py`). SQL is graded by **execution accuracy**: the generated query's result must match the reference query's result, ignoring column names and row order.

The table above was measured before governed metrics and follow-ups were added. The harness now also scores 6 follow-up rewrites, and the next `LLM evaluation` run refreshes every figure.

### A check on the root-cause analysis

Asked why churn rose in Q3 2026, it computes 3.9% to 8.1% (84 of 1,032 customers), the same figures as the board report PDF. APAC accounts for 65% of the rise with 21% of the customer base. Tests check that contributions add up exactly for all four metrics and every split, and that a planted cause is found.

## Use it from Claude Desktop or Cursor

```json
{
  "mcpServers": {
    "jarvis": {
      "command": "python",
      "args": ["-m", "jarvis.mcp_server"],
      "cwd": "/path/to/AI-Data-JARVIS",
      "env": {"PYTHONPATH": "/path/to/AI-Data-JARVIS"}
    }
  }
}
```

Install with `pip install -r requirements-mcp.txt`, and set `command` to the Python of that environment. Set `JARVIS_DATA` and `JARVIS_DOCS` to use your own folders. Tools: `list_tables`, `run_sql`, `search_documents`, `list_metrics`, `explain_change`.

## Run it

```bash
pip install -r requirements-dev.txt
export GEMINI_API_KEY=...          # free key from aistudio.google.com (optional: without it, profiling and search still work)
streamlit run app.py
pytest -q                          # 59 tests, including the UI; uses a scripted LLM, no key needed
python -m jarvis.eval.run          # full evaluation (or --offline for retrieval only)
```

On Streamlit Community Cloud, add `GEMINI_API_KEY` under **App settings → Secrets**. For the scheduled evaluation, add the same key as a GitHub Actions secret.

## Project layout
```
app.py                    Streamlit UI (Ask, Root cause, Auto insights, Document search, Quality, How it works)
jarvis/llm.py             Gemini client: structured output, fallback models, embeddings, usage log; FakeLLM for tests
jarvis/datastore.py       DuckDB store + SQL guard
jarvis/sql_agent.py       text-to-SQL with self-correction
jarvis/documents.py       loaders, page-aware chunking, BM25 + FAISS hybrid retrieval with RRF
jarvis/rag_agent.py       cited answers with citation validation and refusals
jarvis/orchestrator.py    router + data/document synthesis
jarvis/memory.py          follow-up questions -> standalone questions
jarvis/metrics.py         governed metric definitions and period parsing
jarvis/drivers.py         root-cause analysis
jarvis/mcp_server.py      MCP server (read-only tools)
jarvis/profiling.py       automatic profiling and charts
jarvis/report.py          result charts and the PDF report
jarvis/eval/              golden set and evaluation harness
jarvis/demo/              demo data + document generator
tests/                    unit, pipeline and UI tests
```

---
Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics) · [GitHub](https://github.com/ManasiRawas)
