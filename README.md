# JARVIS, the data analyst's assistant

**Give it a table. It checks the data, fixes it with your approval, tells you what matters, answers questions, tests whether the outcome can be predicted, and hands over the work as a report, a workbook and a notebook that reruns.**

**[Open the live app](https://ai-data-jarvis-ew4nkkyz7e2bgj9iwxysh4.streamlit.app)** · Built by [Manasi Rawas](https://linkedin.com/in/manasi-rawas-analytics) · ![CI](https://github.com/ManasiRawas/AI-Data-JARVIS/actions/workflows/ci.yml/badge.svg)

![Briefing](docs/screenshots/briefing.png)

The ring is the dataset: one arc per column, as long as the column is filled in, coloured by whether it can be used. Press the button and JARVIS reads the briefing aloud.

## Why I built it

Most of an analyst's day goes on the same steps: open a file, find out what is wrong with it, clean it, look for what stands out, answer follow-up questions, write it up. The first version of this project (June 2026) showed a CSV's basic statistics. This one does the whole routine, and every step can be checked.

## What it does

| Step | What you get | How it works |
|---|---|---|
| **Briefing** | The condition of the data and the findings that matter most for one column you choose | Chi-squared or Kruskal-Wallis test per column, corrected for multiple testing, ranked by **effect size**. The strongest combined group is found on half the rows and measured on the other half. Also says what is safe to ignore. |
| **Clean** | Proposed fixes with the reason, the code and before/after values. You switch off what you disagree with | Eleven checks: names, stray spaces, placeholders, duplicate spellings, broken ranges, numbers and dates stored as text, duplicates, constant columns, slipped decimals, blanks, extremes. Blanks are labelled, never guessed. |
| **Explore** | Any measure split by any column or two, with filters, trend and spread | Plotly |
| **Ask** | Plain-English questions with the SQL and the reading shown | A reader matches your words to columns and values and writes SQL, **no AI needed**. Harder questions go to Gemini, whose SQL must pass a guard. |
| **Predict** | Whether the outcome can be predicted, from what, and a case to try | Gradient boosting scored on unseen rows, permutation importance, leak warning, personal characteristics off by default |
| **Hand over** | HTML report, Excel workbook, Jupyter notebook, cleaning script, clean CSV | The exported code is the code the app ran. A test executes the notebook and checks that it gives the same model score. |

| Clean | Predict |
|---|---|
| ![Clean](docs/screenshots/clean.png) | ![Predict](docs/screenshots/predict.png) |

| Findings in a messy export | Ask, without AI |
|---|---|
| ![Orders](docs/screenshots/orders.png) | ![Ask](docs/screenshots/ask.png) |

## What it finds in the example data

**Data scientists changing jobs** ([Kaggle, CC0](https://www.kaggle.com/arashnic/hr-analytics-job-change-of-data-scientists), 19,158 people, 25% looking to change):
- 55% of people from the least developed cities are looking, against 10% from the most developed.
- 41% of people who left company size blank are looking, against 25% overall. Filling those blanks with the most common value would have erased this.
- Training hours make no meaningful difference.
- The model ranks people correctly 80% of the time (AUC 0.80). Its top 30% holds 69% of those looking.

**Online orders** (invented, 6,048 rows, with export problems and three patterns planted on purpose): JARVIS finds the jump in returns in the last month, late deliveries and Footwear. The tests check this.

**Nimbus** (invented company, 3 tables and 6 PDFs): questions that need several tables or the documents, plus **root cause** on governed metrics.

## Design decisions

- **It works without AI.** Cleaning, findings, most questions, prediction and exports are ordinary code. When Gemini is busy or missing, JARVIS says so and still answers what it can.
- **It shows its reading.** Every answer says how the question was understood and which words were not used.
- **One source of truth for cleaning.** A fix is a line of pandas. The app runs that line and exports the same line.
- **Rejecting a fix has consequences.** Later checks look at the table your choices produce, so the proposals stay consistent.
- **Association, not cause.** The app says so where it matters.

```mermaid
flowchart LR
  F[File] --> C[Clean<br/>11 checks, you approve] --> A[Findings<br/>tests + effect size]
  C --> Q{Question}
  Q -->|understood| L[Local reader<br/>words to SQL] --> G[SQL guard] --> D[(DuckDB)]
  Q -->|harder| M[Gemini<br/>SQL + documents] --> G
  C --> P[Model<br/>unseen rows]
  A & D & P --> H[Report, Excel, notebook]
```

## The AI part, measured

On the Nimbus questions with known answers (`gemini-3.5-flash-lite`, 14 December 2026): text-to-SQL 93% (14 of 15), document answers, citations, refusals of unanswerable questions and routing 100%. That run came before the governed-metric changes of 23 December. Details in `jarvis/eval/results.json` and on the app's **Under the hood** page.

Model-written SQL must be one read-only `SELECT` on known tables, with no file or system functions; DuckDB's external access is switched off as well. Document answers must cite a page or they are refused. Questions about a governed metric use its exact definition instead of model-written SQL.

## Limits

- The local reader handles one table: counts, averages, totals, shares, rankings, filters, trends and correlations.
- Two-value and number columns can be studied. Outcomes with three or more categories cannot yet.
- Findings use at most 100,000 rows and the model 40,000, picked at random.

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py            # set GEMINI_API_KEY for the AI part (optional)
pytest -q                       # 77 tests, no key needed
python -m jarvis.mcp_server     # the company tools inside Claude Desktop, Cursor and other MCP clients
```

```
app.py                  the app
jarvis/cleaning.py      problems, fixes, exported script
jarvis/findings.py      tests, effect sizes, strongest group, trends
jarvis/ask_local.py     plain English to SQL without AI
jarvis/predict.py       model, importance, leak check
jarvis/handover.py      report, workbook, notebook
jarvis/ui.py            the ring and the visual style
jarvis/{sql_agent,rag_agent,orchestrator,documents,llm}.py   the AI part
jarvis/{metrics,drivers}.py   governed metrics and root cause
data/samples/           example tables and the script that builds the messy one
tests/                  engine, app and exported-code tests
```
