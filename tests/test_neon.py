"""The command bar, the drop zone's parcels and files saved in older encodings."""
import gzip
import io
import json

import pandas as pd
import pytest

from ada.bigfile import load
from ada.command import command
from ada.dropzone import unpack

VIEWS = ["Briefing", "Clean", "Explore", "Compare", "Ask", "Predict", "Hand over", "Under the hood"]
DF = pd.DataFrame({"city": ["Pune", "Delhi", "Jaipur"] * 4, "company_size": ["1-9", "10+"] * 6, "amount": range(12)})


@pytest.mark.parametrize("said,want", [
    ("predict", {"view": "Predict"}), ("Clean the data.", {"view": "Clean"}), ("ADA, go to hand over", {"view": "Hand over"}), ("show me the charts", {"view": "Explore"}),
    ("compare Pune and Delhi", {"view": "Compare", "by": "city", "a": "Pune", "b": "Delhi"}), ("explore company size", {"view": "Explore", "column": "company_size"}),
])
def test_commands_open_the_right_screen(said, want):
    assert command(said, VIEWS, DF) == want


@pytest.mark.parametrize("said", ["how many rows by city?", "compare sales and profit", "predict sales for next month", "show me average amount by city", "root cause"])
def test_questions_stay_questions(said):
    assert command(said, VIEWS, DF) is None


def parcel(*files):
    head = json.dumps([{"name": n, "size": s, "total": t, "gz": z, "len": len(b)} for n, s, t, z, b in files]).encode()
    return len(head).to_bytes(4, "big") + head + b"".join(f[4] for f in files)


def test_a_sampled_file_keeps_its_real_row_count():
    csv = DF.to_csv(index=False).encode()
    a, b = unpack(parcel(("big.csv", 8 * 10**8, 10_000_000, True, gzip.compress(csv)), ("../notes.txt", 5, 0, False, b"hello")))
    got = a.table()
    assert len(got.df) == 12 and got.total == 10_000_000 and got.sampled
    assert b.name == "notes.txt" and b.data == b"hello" and not b.is_table


def test_older_encodings_are_read():
    got = load(io.BytesIO("name;score\nRené;1\nZoë;2\n".encode("cp1252")), "old.csv")
    assert got.df["name"].tolist() == ["René", "Zoë"]
