"""
In-memory analytical store (DuckDB) for uploaded or demo tables, plus the SQL guard.

The guard is the main safety layer for model-written SQL: exactly one read-only
SELECT statement, only over the loaded tables, no file/network/system functions,
and a row limit. DuckDB external access is also switched off at connection level.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

MAX_ROWS = 1000
BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text", "read_blob",
    "glob", "parquet_scan", "csv_scan", "sniff_csv", "query", "query_table", "getenv", "current_setting",
    "duckdb_settings", "duckdb_extensions", "duckdb_secrets", "pragma_storage_info", "system",
}


class UnsafeSQL(ValueError):
    pass


def _is_text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def clean_name(name: str) -> str:
    n = re.sub(r"[^0-9a-zA-Z_]+", "_", Path(name).stem).strip("_").lower() or "table"
    return f"t_{n}" if n[0].isdigit() else n


def guard_sql(sql: str, allowed_tables: set[str], limit: int = MAX_ROWS) -> str:
    """Validate model-written SQL and return a safe, limited version (raises UnsafeSQL)."""
    sql = sql.strip().rstrip(";")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"Could not parse SQL: {e}") from e
    if len(statements) != 1:
        raise UnsafeSQL("Exactly one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQL(f"Only SELECT queries are allowed (got {tree.key.upper()}).")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command,
                             exp.Copy, exp.Attach, exp.Set, exp.Pragma, exp.Use, exp.Merge)):
            raise UnsafeSQL(f"Statement type {node.key.upper()} is not allowed.")
        if isinstance(node, exp.Func):
            fname = (node.sql_name() if not isinstance(node, exp.Anonymous) else node.name).lower()
            if fname in BLOCKED_FUNCTIONS:
                raise UnsafeSQL(f"Function {fname}() is not allowed.")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if isinstance(t.this, exp.Literal) or "." in t.sql() and t.db:
            raise UnsafeSQL("Reading files or other schemas is not allowed.")
        if name and name not in allowed_tables and name not in ctes:
            raise UnsafeSQL(f"Unknown table '{t.name}'. Available: {', '.join(sorted(allowed_tables))}.")
    if isinstance(tree, exp.Select) and tree.args.get("limit") is None:
        tree = tree.limit(limit)
    return tree.sql(dialect="duckdb")


@dataclass
class DataStore:
    con: duckdb.DuckDBPyConnection = field(default_factory=lambda: duckdb.connect(":memory:"))
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self):
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")

    def add(self, name: str, df: pd.DataFrame) -> str:
        name = clean_name(name)
        df = df.copy()
        df.columns = [clean_name(str(c)) if not re.fullmatch(r"[a-z_][a-z0-9_]*", str(c)) else str(c) for c in df.columns]
        for c in df.columns:  # parse obvious date columns so date functions work
            if _is_text(df[c]) and re.search(r"date|month|_at$|time|day", c):
                parsed = pd.to_datetime(df[c], errors="coerce")
                present = df[c].notna()
                if present.any() and parsed[present].notna().mean() > 0.9:
                    df[c] = parsed
        self.tables[name] = df
        self.con.register(name, df)
        return name

    @classmethod
    def from_files(cls, paths: list[Path]) -> "DataStore":
        store = cls()
        for p in paths:
            store.add(p.stem, read_table(p))
        return store

    def schema_prompt(self, sample_rows: int = 3) -> str:
        """Compact schema description for the model: columns, types, examples, value ranges."""
        parts = []
        for name, df in self.tables.items():
            cols = []
            for c in df.columns:
                s = df[c]
                desc = f"{c} {self._type(s)}"
                if _is_text(s) or str(s.dtype) == "category":
                    vals = s.dropna().astype(str).value_counts()
                    if len(vals) <= 12:
                        desc += f" values: {', '.join(vals.index[:12])}"
                    else:
                        desc += f" e.g. {', '.join(vals.index[:3])} ({s.nunique()} distinct)"
                elif pd.api.types.is_numeric_dtype(s) and s.notna().any():
                    desc += f" range {s.min():g}..{s.max():g}"
                elif pd.api.types.is_datetime64_any_dtype(s) and s.notna().any():
                    desc += f" range {s.min():%Y-%m-%d}..{s.max():%Y-%m-%d}"
                cols.append("  - " + desc)
            parts.append(f"TABLE {name} ({len(df):,} rows)\n" + "\n".join(cols))
        return "\n\n".join(parts)

    @staticmethod
    def _type(s: pd.Series) -> str:
        if pd.api.types.is_bool_dtype(s):
            return "BOOLEAN"
        if pd.api.types.is_integer_dtype(s):
            return "INTEGER"
        if pd.api.types.is_numeric_dtype(s):
            return "DOUBLE"
        if pd.api.types.is_datetime64_any_dtype(s):
            return "TIMESTAMP"
        return "VARCHAR"

    def run(self, sql: str) -> tuple[str, pd.DataFrame]:
        safe = guard_sql(sql, set(self.tables))
        return safe, self.con.execute(safe).df()


def read_table(path_or_buffer, filename: str | None = None) -> pd.DataFrame:
    name = (filename or str(path_or_buffer)).lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path_or_buffer)
    elif name.endswith(".parquet"):
        df = pd.read_parquet(path_or_buffer).reset_index(drop=True)
    else:
        df = pd.read_csv(path_or_buffer, sep=None, engine="python")
    if not df.columns.is_unique:  # a repeated header would make a column ambiguous
        seen: dict[str, int] = {}
        names = []
        for c in map(str, df.columns):
            seen[c] = seen.get(c, 0) + 1
            names.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
        df.columns = names
    return df
