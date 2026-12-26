"""
Where people hand ADA their files.

The browser does the heavy part (see drop/worker.js): a CSV is counted in full and sampled there, so a
file of 800 MB arrives as a few MB and cannot exhaust the server's memory. Other files arrive as they are, with a limit.
"""
from __future__ import annotations

import io
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import streamlit.components.v1 as components

from ada.bigfile import Loaded, load

TABLES = (".csv", ".tsv", ".xlsx", ".xls", ".parquet")
MOST = 300_000_000                      # never unpack more than this, whatever arrives
_drop = components.declare_component("ada_drop", path=str(Path(__file__).parent / "drop"))


@dataclass
class Received:
    name: str
    size: int                           # of the file on the person's computer
    total: int                          # rows in the whole file, when the browser counted them
    data: bytes

    @property
    def is_table(self) -> bool:
        return self.name.lower().endswith(TABLES)

    def table(self) -> Loaded:
        got = load(io.BytesIO(self.data), self.name)
        return Loaded(got.df, max(self.total, got.total)) if self.total > got.total * 1.001 else got


def unpack(raw: bytes) -> list[Received]:
    n = int.from_bytes(raw[:4], "big")
    head, at, out = json.loads(raw[4:4 + n]), 4 + n, []
    for h in head:
        body = raw[at:at + int(h["len"])]
        at += int(h["len"])
        if h["gz"]:
            z = zlib.decompressobj(31)
            body = z.decompress(body, MOST)
            if z.unconsumed_tail:
                raise ValueError(f"{h['name']} is too big once unpacked.")
        out.append(Received(Path(str(h["name"])).name, int(h["size"]), int(h["total"]), body))
    return out


def zone(key: str, one: bool = False) -> list[Received]:
    """Show the drop zone. Returns the files once, in the run that follows a drop."""
    accept = ",".join(TABLES if one else (*TABLES, ".pdf", ".docx", ".txt", ".md"))
    raw = _drop(one=one, accept=accept, key=key, default=None)
    return unpack(bytes(raw)) if raw else []
