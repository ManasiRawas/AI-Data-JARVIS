# ADA, the Analyst's Data Assistant

**Give it a table. It checks the data, fixes it with your approval, tells you what matters, answers questions, tests whether the outcome can be predicted, and hands over the work as a report, a workbook and a notebook that reruns.**

**[Open the live app](https://ai-data-jarvis-ew4nkkyz7e2bgj9iwxysh4.streamlit.app)** · Built by [Manasi Rawas](https://linkedin.com/in/manasi-rawas-analytics) · ![CI](https://github.com/ManasiRawas/AI-Data-JARVIS/actions/workflows/ci.yml/badge.svg)

![Briefing](docs/screenshots/briefing.png)

The ring is the dataset: one arc per column, as long as the column is filled in, shaded by whether it can be used. Click an arc to study that column. Press **Talk to ADA**, ask a question out loud, and she answers aloud with the chart.

ADA is named after Ada Lovelace. This project was called JARVIS until December 2026.

## Why I built it

Most of an analyst's day goes on the same steps: open a file, find out what is wrong with it, clean it, look for what stands out, answer follow-up questions, write it up. The first version of this project (June 2026) showed a CSV's basic statistics. This one does the whole routine, and every step can be checked.

## What it does

| Step | What you get | How it works |
|---|---|---|
| **Briefing** | The condition of the data and the findings that matter most for one column you choose | Chi-squared or Kruskal-Wallis test per column, corrected for multiple testing, ranked by **effect size**. The strongest combined group is found on half the rows and measured on the other half. Also says what is safe to ignore. |
| **Clean** | Proposed fixes with the reason, the code and before/after values. You switch off what you disagree with | Eleven checks: names, stray spaces, placeholders, duplicate spellings, broken ranges, numbers and dates stored as text, duplicates, constant columns, slipped decimals, blanks, extremes. Blanks are labelled, never guessed. |
| **Explore** | Any measure split by any column or two, with filters, trend and spread | Plotly |
| **Compare** | What differs between two groups, two months, or this file and last month's | One effect size per column, so numbers and categories rank together; differences that could be chance are set aside |
| **Ask** | Plain-English questions with the SQL and the reading shown | A reader matches your words to columns and values and writes SQL, **no AI needed**. Harder questions go to Gemini, whose SQL must pass a guard. |
| **Predict** | Whether the outcome can be predicted, from what, and a case to try | Gradient boosting scored on unseen rows, permutation importance, leak warning, personal characteristics off by default |
| **Hand over** | HTML report, Excel workbook, Jupyter notebook, cleaning script, clean CSV | The exported code is the code the app ran. A test executes the notebook and checks that it gives the same model score. |

| Clean | Predict |
|---|---|
| ![Clean](docs/screenshots/clean.png) | ![Predict](docs/screenshots/predict.png) |

| Findings in a messy export | Ask, without AI |
|---|---|
| ![Orders](docs/screenshots/orders.png) | ![Ask](docs/screenshots/ask.png) |

![Compare](docs/screenshots/compare.png)

## What it finds in the example data

**Data scientists changing jobs** ([Kaggle, CC0](https://www.kaggle.com/arashnic/hr-analytics-job-change-of-data-scientists), 19,158 people, 25% looking to change):
- 55% of people from the least developed cities are looking, against 10% from the most developed.
- 41% of people who left company size blank are looking, against 25% overall. Filling those blanks with the most common value would have erased this.
- Training hours make no meaningful difference.
- The model ranks people correctly 80% of the time (AUC 0.80). Its top 30% holds 69% of those looking.

**Online orders** (invented, 6,048 rows, with export problems and three patterns planted on purpose): ADA finds the jump in returns in the last month, late deliveries and Footwear. The tests check this.

**Nimbus** (invented company, 3 tables and 6 PDFs): questions that need several tables or the documents, plus **root cause** on governed metrics.

## Design decisions

- **It works without AI.** Cleaning, findings, most questions, prediction and exports are ordinary code. When Gemini is busy or missing, ADA says so and still answers what it can.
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

## Big files

CSV files can be any size. The browser reads the file itself: it counts every row, keeps an even random sample of up to 300,000 (reservoir sampling in a Web Worker) and sends only that, compressed. The server never sees the rest, so a big file cannot exhaust its memory. Measured with a 767 MB CSV of 15.6 million rows on two processor cores: ready in 14 seconds, server peak 540 MB to load it and 940 MB with every screen and the Excel workbook built; two such files at the same time peaked at 1.6 GB, on a free server with about 2.7 GB. Past 1.7 GB the app drops everything it can work out again. Averages and shares hold for the whole file; the app shows the factor for counts and totals.

## The AI part, measured

On the Nimbus questions with known answers (`gemini-3.5-flash-lite`, 14 December 2026): text-to-SQL 93% (14 of 15), document answers, citations, refusals of unanswerable questions and routing 100%. That run came before the governed-metric changes of 23 December. Details in `ada/eval/results.json` and on the app's **Under the hood** page.

Model-written SQL must be one read-only `SELECT` on known tables, with no file or system functions; DuckDB's external access is switched off as well. Document answers must cite a page or they are refused. Questions about a governed metric use its exact definition instead of model-written SQL.

## Limits

- The local reader handles one table: counts, averages, totals, shares, rankings, filters, trends and correlations.
- Two-value and number columns can be studied. Outcomes with three or more categories cannot yet.
- Findings use at most 100,000 rows and the model 40,000, picked at random.

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py            # set GEMINI_API_KEY for the AI part (optional)
pytest -q                       # 86 tests, no key needed
python -m ada.mcp_server        # the company tools inside Claude Desktop, Cursor and other MCP clients
```

```
app.py                  the app
ada/cleaning.py         problems, fixes, exported script
ada/findings.py         tests, effect sizes, strongest group, trends
ada/ask_local.py        plain English to SQL without AI
ada/predict.py          model, importance, leak check
ada/handover.py         report, workbook, notebook
ada/compare.py          what differs between two sets of rows
ada/bigfile.py          files too big for memory
ada/core/               the talking ring (canvas, speech)
ada/sky/                the sparkles behind the page (canvas)
ada/drop/               the drop zone and its worker, which samples big files in the browser
ada/command.py          the bar at the bottom: commands open screens, everything else is a question
ada/ui.py               the visual style
ada/{sql_agent,rag_agent,orchestrator,documents,llm}.py   the AI part
ada/{metrics,drivers}.py   governed metrics and root cause
data/samples/           example tables and the script that builds the messy one
tests/                  engine, app and exported-code tests
```
