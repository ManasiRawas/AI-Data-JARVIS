"""The analyst engine: cleaning, findings, questions, prediction and the files it hands over."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ada.ask_local import read
from ada.cleaning import column_status, review, run_code, script
from ada.datastore import DataStore
from ada.findings import analyse, breakdown, focus_for, guess_focus
from ada.handover import notebook, report, workbook
from ada.predict import train

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.fixture(scope="module")
def hr():
    raw = pd.read_csv(SAMPLES / "hr_job_change.csv")
    fixes, df = review(raw)
    return raw, fixes, df, focus_for(df, "target", "are looking to change jobs", "people")


@pytest.fixture(scope="module")
def orders():
    raw = pd.read_csv(SAMPLES / "online_orders_messy.csv")
    fixes, df = review(raw)
    return raw, fixes, df, focus_for(df, "returned", "are returned", "orders")


def test_cleaning_finds_the_planted_problems(orders):
    raw, fixes, df, _ = orders
    ids = {f.id for f in fixes if f.enabled}
    assert {"names", "spaces:city", "spelling:city", "spelling:category", "placeholder:payment_mode", "number:unit_price", "date:order_date", "duplicates", "constant", "typo:order_value"} <= ids
    assert len(raw) - len(df) == 48 and df["city"].nunique() == 6 and df["order_date"].max() == pd.Timestamp("2026-11-30")
    assert df["order_value"].max() < 50_000


def test_cleaning_never_guesses_by_default(hr):
    raw, fixes, df, _ = hr
    assert (df["gender"] == "Unknown").sum() == raw["gender"].isna().sum()
    assert not next(f for f in fixes if f.id == "blank:experience").enabled
    assert set(df["experience"].dropna()) == set(range(22))
    assert "10-49" in set(df["company_size"]) and "10/49" not in set(df["company_size"])


def test_clean_table_needs_nothing_more(hr):
    again, _ = review(hr[2])
    assert not [f for f in again if f.enabled]


def test_rejecting_a_fix_changes_the_later_ones(hr):
    fixes, df = review(hr[0], {"number:experience": False})
    assert "blank:experience" in {f.id for f in fixes} and (df["experience"] == "Unknown").sum() == 65
    st = column_status(hr[0], fixes)
    assert next(s for s in st if s["column"] == "experience")["ready"] is False


def test_codes_with_leading_zeros_stay_text():
    _, df = review(pd.DataFrame({"pin": ["0411", "0560", "0110", "0400"] * 30, "x": range(120)}))
    assert df["pin"].iloc[0] == "0411"


def test_column_names_cannot_inject_code():
    nasty = "x'] = 1; raise SystemExit #"
    _, df = review(pd.DataFrame({nasty: ["a", "A", "a ", None] * 30, "n": range(120)}))
    assert len(df) == 120
    assert run_code(pd.DataFrame({"a": [1]}), "df['a'] = df['a'] + 1")["a"].iloc[0] == 2


def test_findings_match_a_hand_calculation(hr):
    df, f = hr[2], hr[3]
    an = analyse(df, f)
    t = breakdown(df, f, "company_size").set_index("group")
    assert t.loc["Unknown", "value"] == pytest.approx(df.loc[df.company_size == "Unknown", "target"].mean())
    assert an.findings[0].column == "city_development_index" and an.no_effect == ["training_hours"]
    assert "enrollee_id" in an.skipped


def test_planted_patterns_are_found(orders):
    an = analyse(orders[2], orders[3])
    assert an.findings[0].kind == "trend" and "November 2026" in an.findings[0].title
    cols = [f.column for f in an.findings]
    assert "delivery_days" in cols and "category" in cols
    assert {"city", "customer_segment"} <= set(an.no_effect)


def test_noise_gives_no_findings():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"c{i}": rng.choice(list("abcd"), 3000) for i in range(12)} | {"outcome": rng.integers(0, 2, 3000)})
    assert analyse(df, focus_for(df, "outcome")).findings == []


def test_a_copy_of_the_outcome_is_set_aside():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 800)
    df = pd.DataFrame({"churned": y, "status": np.where(y, "gone", "here"), "plan": rng.choice(["a", "b"], 800)})
    assert guess_focus(df) == "churned"
    an = analyse(df, focus_for(df, "churned"))
    assert an.same == ["status"] and an.findings == []


def test_questions(hr, orders):
    def go(q, d, table, aliases):
        s = DataStore()
        s.add(table, d[2])
        return read(q, d[2], s, table, d[3], aliases, d[0])

    df = hr[2]
    a = {"looking to change jobs": "target"}
    assert f"{(df.education_level == 'Masters').sum():,}" in go("How many people have a Masters?", hr, "hr", a).text
    r = go("average training hours by education level", hr, "hr", a)
    assert r.df.set_index("education_level")["value"]["Masters"] == pytest.approx(df[df.education_level == "Masters"].training_hours.mean())
    r = go("how many people have more than 10 years experience?", hr, "hr", a)
    assert f"{(df.experience > 10).sum():,}" in r.text
    assert go("which columns have blanks?", hr, "hr", a).df["blanks"].iloc[0] == hr[0].isna().sum().max()
    assert go("why do people leave?", hr, "hr", a) is None
    assert go("average zebra experience", hr, "hr", a).unused == ["zebra"]
    o = orders[2]
    r = go("total order value by month in 2026", orders, "orders", {})
    assert len(r.df) == 11 and r.df["value"].sum() == pytest.approx(o[o.order_date.dt.year == 2026].order_value.sum())
    r = go("return rate by category", orders, "orders", {"return rate": "returned"})
    assert "**Footwear** has the highest" in r.text


def test_model_is_honest(hr):
    m = train(hr[2], hr[3])
    assert 0.75 < m.score < 0.85 and "gender" in m.left_out and "enrollee_id" in m.left_out
    assert m.predict({"city_development_index": 0.5}) > m.predict({"city_development_index": 0.93})
    rng = np.random.default_rng(1)
    noise = pd.DataFrame({"a": rng.normal(size=2000), "b": rng.normal(size=2000), "y": rng.integers(0, 2, 2000)})
    assert "no better than chance" in train(noise, focus_for(noise, "y")).verdict
    with pytest.raises(ValueError):
        train(noise.head(50), focus_for(noise, "y"))


@pytest.mark.parametrize("name", ["hr", "orders"])
def test_exported_code_reproduces_the_app(name, request, tmp_path):
    raw, fixes, df, focus = request.getfixturevalue(name)
    file = {"hr": "hr_job_change.csv", "orders": "online_orders_messy.csv"}[name]
    an, m = analyse(df, focus), train(df, focus)
    (tmp_path / file).write_bytes((SAMPLES / file).read_bytes())
    nb = json.loads(notebook(file, fixes, an, m.features))
    (tmp_path / "nb.py").write_text("\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code"), encoding="utf-8")
    (tmp_path / "clean.py").write_text(script(fixes, file), encoding="utf-8")
    for s in ("nb.py", "clean.py"):
        out = subprocess.run([sys.executable, s], cwd=tmp_path, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-800:]
        if s == "nb.py":
            assert f"score on unseen rows: {round(m.score, 3)}" in out.stdout
        assert pd.read_csv(tmp_path / f"cleaned_{file}").shape == df.shape
    book = pd.read_excel(io.BytesIO(workbook(df, fixes, an)), sheet_name=None)
    assert list(book) == ["Findings", "Clean data", "Cleaning log"] and len(book["Clean data"]) == len(df)
    page = report("<script>x</script>", *df.shape, (1, 2, 3), fixes, an, m.verdict).decode()
    assert "<script>" not in page and "What matters" in page


def test_compare_ranks_real_differences_and_ignores_chance():
    import numpy as np
    from ada.compare import compare
    r = np.random.default_rng(1)
    a = pd.DataFrame({"spend": r.normal(100, 20, 800), "city": r.choice(["Pune", "Delhi"], 800), "noise": r.normal(0, 1, 800), "old": 1})
    b = pd.DataFrame({"spend": r.normal(120, 20, 700), "city": r.choice(["Pune", "Delhi"], 700, p=[.8, .2]), "noise": r.normal(0, 1, 700), "new": 1})
    c = compare(a, b)
    assert [z.column for z in c.changes] == ["spend", "city"] and "noise" in c.same
    assert c.only_a == ["old"] and c.only_b == ["new"]


def test_big_files_are_counted_in_full_and_sampled(tmp_path):
    import io
    from ada import bigfile
    n = 60_000
    raw = pd.DataFrame({"id": range(n), "city": ["Pune", "Delhi", "Goa"] * (n // 3), "spend": 5.5}).to_csv(index=False).encode()
    old, bigfile.BIG = bigfile.BIG, 1000
    try:
        got = bigfile.load(io.BytesIO(raw), "orders.csv", sample=5000)
    finally:
        bigfile.BIG = old
    assert got.total == n and len(got.df) == 5000 and got.sampled and set(got.df["city"]) == {"Pune", "Delhi", "Goa"}
