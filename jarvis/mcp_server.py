"""
JARVIS as an MCP server, so Claude Desktop, Cursor or any other MCP client can use its tools.

    python -m jarvis.mcp_server            # stdio

The client brings its own model, so no API key is needed here. Every tool is read-only, and SQL goes through the same
guard as in the app. JARVIS_DATA and JARVIS_DOCS can point to your own folders.
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .datastore import DataStore, UnsafeSQL
from .documents import DocIndex
from .drivers import explain
from .metrics import MetricStore, find_periods

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("JARVIS_DATA", ROOT / "data" / "demo"))
DOCS = Path(os.getenv("JARVIS_DOCS", ROOT / "docs" / "demo"))
MAX_ROWS = 100

server = MCPServer("jarvis", instructions="Query business tables with SQL, search company documents and explain changes in governed metrics. "
                   "Call list_tables before writing SQL. Prefer governed metrics over your own definitions.")
_cache: dict = {}


def store() -> DataStore:
    if "store" not in _cache:
        _cache["store"] = DataStore.from_files(sorted(p for p in DATA.iterdir() if p.suffix.lower() in {".csv", ".xlsx", ".parquet"}))
    return _cache["store"]


def docs() -> DocIndex:
    if "docs" not in _cache:
        files = [(p.name, p.read_bytes()) for p in sorted(DOCS.iterdir()) if p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}] if DOCS.exists() else []
        _cache["docs"] = DocIndex.from_files(files) if files else DocIndex([])
    return _cache["docs"]


def metrics() -> MetricStore:
    if "metrics" not in _cache:
        f = DATA / "metrics.yaml"
        _cache["metrics"] = MetricStore.load(f) if f.exists() else MetricStore()
    return _cache["metrics"]


@server.tool()
def list_tables() -> str:
    """Tables with their columns, types, example values and ranges."""
    return store().schema_prompt()


@server.tool()
def run_sql(sql: str) -> str:
    """Run one read-only DuckDB SELECT. Returns CSV, at most 100 rows."""
    try:
        _, df = store().run(sql)
    except UnsafeSQL as e:
        return f"Blocked: {e}"
    except Exception as e:  # noqa: BLE001 - the client model needs the message to fix its query
        return f"SQL error: {str(e).splitlines()[0]}"
    more = f"\n({len(df):,} rows, first {MAX_ROWS} shown)" if len(df) > MAX_ROWS else ""
    return df.head(MAX_ROWS).to_csv(index=False) + more


@server.tool()
def search_documents(query: str, results: int = 5) -> str:
    """Find passages in the company documents. Cite the file and page shown with each one."""
    hits = docs().search(query, max(1, min(results, 10)))
    return "\n\n".join(f"[{c.cite}]\n{c.text}" for c, _ in hits) or "Nothing found."


@server.tool()
def list_metrics() -> str:
    """Governed business metrics with their official definitions and the dimensions they can be split by."""
    return "\n".join(f"{m.name}: {m.definition} Split by: {', '.join(m.dimensions)}." for m in metrics().metrics.values()) or "No governed metrics are defined."


@server.tool()
def explain_change(metric: str, before: str, after: str) -> str:
    """Which segments drove a change in a governed metric. Periods look like 'Q2 2026', 'Jul 2026' or '2025'."""
    m = metrics().metrics.get(metric)
    if not m:
        return f"Unknown metric '{metric}'. Available: {', '.join(metrics().metrics) or 'none'}."
    a, b = find_periods(before, 2026), find_periods(after, 2026)
    if not a or not b:
        return "I could not read the periods. Use 'Q2 2026', 'Jul 2026' or '2025'."
    try:
        return explain(store(), m, a[0], b[0]).facts(6)
    except ValueError as e:
        return str(e)


if __name__ == "__main__":
    server.run()
