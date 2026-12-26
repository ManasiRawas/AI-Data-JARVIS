"""
Files too big to hold in memory.

In the app, the browser counts a big CSV and sends a random sample of it (see dropzone.py). What arrives
is read here by DuckDB, which streams from disk. Used directly, this also samples files of any size.
"""
from __future__ import annotations

import io
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from ada.datastore import read_table

BIG = 25 * 1024 * 1024          # above this, stream from disk
SAMPLE = 300_000


@dataclass
class Loaded:
    df: pd.DataFrame
    total: int                  # rows in the whole file

    @property
    def sampled(self) -> bool:
        return len(self.df) < self.total


def _is_utf8(path: Path) -> bool:
    try:
        with path.open(encoding="utf-8") as f:
            while f.read(1 << 22):
                pass
        return True
    except UnicodeDecodeError:
        return False


def load(file, name: str, sample: int = SAMPLE) -> Loaded:
    """Read an uploaded table of any size. `file` is a binary file-like object."""
    size = getattr(file, "size", None) or file.seek(0, os.SEEK_END)
    file.seek(0)
    kind = Path(name).suffix.lower()
    if kind in (".xlsx", ".xls") or (size <= BIG and kind != ".parquet"):
        if kind not in (".xlsx", ".xls"):
            data = file.read()
            try:
                data.decode("utf-8")
            except UnicodeDecodeError:      # older Excel exports
                data = data.decode("cp1252", "replace").encode()
            file = io.BytesIO(data)
        df = read_table(file, name)
        return Loaded(df if len(df) <= sample else df.sample(sample, random_state=7).reset_index(drop=True), len(df))
    with tempfile.TemporaryDirectory(prefix="ada_") as d:
        path = Path(d) / f"upload{kind}"
        with path.open("wb") as out:
            shutil.copyfileobj(file, out, 4 * 1024 * 1024)
        if kind in (".csv", ".tsv") and not _is_utf8(path):
            path.write_bytes(path.read_bytes().decode("cp1252", "replace").encode())
        con = duckdb.connect(config={"memory_limit": "700MB", "temp_directory": d, "threads": 2})
        source = "read_parquet(?)" if kind == ".parquet" else "read_csv(?, sample_size=200000, ignore_errors=true, null_padding=true)"
        total = con.execute(f"SELECT count(*) FROM {source}", [str(path)]).fetchone()[0]
        pick = f" USING SAMPLE reservoir({int(sample)} ROWS) REPEATABLE (7)" if total > sample else ""
        df = con.execute(f"SELECT * FROM (SELECT * FROM {source}){pick}", [str(path)]).df()
        con.close()
    for c in df.columns:        # DuckDB returns some whole numbers as decimals; keep the types the rest of the app expects
        if str(df[c].dtype).startswith("timedelta"):
            df[c] = df[c].astype(str)
    return Loaded(df, int(total))
