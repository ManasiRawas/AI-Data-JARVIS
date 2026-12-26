"""
Can the focus be predicted from the other columns, and which ones carry the signal?

A gradient-boosted model is scored on rows it never saw and compared with a naive
guess. Identifiers and personal characteristics (gender, age...) stay out unless the
analyst turns them on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .cleaning import is_id, is_number, is_text, snake
from .findings import SENSITIVE, Focus

MAX_ROWS = 40_000


@dataclass
class Model:
    focus: Focus
    pipe: Pipeline
    features: list[str]
    left_out: dict[str, str]
    score: float                 # AUC or R2
    baseline: float
    error: float | None
    importance: pd.DataFrame
    lift: pd.DataFrame
    n_train: int
    n_test: int
    defaults: dict = field(default_factory=dict)
    leak: str | None = None

    @property
    def verdict(self) -> str:
        if self.focus.kind == "share":
            s = self.score
            word = "no better than chance" if s < 0.55 else "weak" if s < 0.65 else "useful" if s < 0.85 else "strong" if s < 0.97 else "suspiciously perfect"
            return f"The signal is {word}: given one row that does and one that does not, the model ranks them correctly {s:.0%} of the time (a coin flip gets 50%)."
        s = max(self.score, 0)
        word = "very little" if s < 0.05 else "a little" if s < 0.25 else "a fair amount" if s < 0.6 else "most"
        return f"The other columns explain {word} of the variation ({s:.0%}). A typical prediction is off by {self.focus.show(self.error)}, against {self.focus.show(self.baseline)} if you always guess the median."

    def predict(self, row: dict) -> float:
        X = pd.DataFrame([{**self.defaults, **row}])[self.features]
        return float(self.pipe.predict_proba(X)[0, 1]) if self.focus.kind == "share" else float(self.pipe.predict(X)[0])


def candidates(df: pd.DataFrame, focus: Focus, use_sensitive: bool = False, leave_out: tuple = ()) -> tuple[list[str], dict[str, str]]:
    keep, out = [], {}
    for c in df.columns:
        if c == focus.column:
            continue
        if c in leave_out:
            out[c] = "you left it out"
        elif is_id(df[c], c):
            out[c] = "identifier"
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            out[c] = "date"
        elif df[c].nunique() < 2:
            out[c] = "one value"
        elif is_text(df[c]) and df[c].nunique() > 200:
            out[c] = "free text"
        elif re.search(SENSITIVE, snake(c)) and not use_sensitive:
            out[c] = "personal characteristic"
        else:
            keep.append(c)
    return keep, out


def pipeline(df: pd.DataFrame, features: list[str], kind: str) -> Pipeline:
    text = [c for c in features if not is_number(df[c])]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1, max_categories=60)
    prep = ColumnTransformer([("text", enc, text)], remainder="passthrough", verbose_feature_names_out=False)
    Est = HistGradientBoostingClassifier if kind == "share" else HistGradientBoostingRegressor
    extra = {} if kind == "share" else {"loss": "squared_error"}
    return Pipeline([("prep", prep), ("model", Est(max_iter=150, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=30, random_state=7, **extra))])


def train(df: pd.DataFrame, focus: Focus, use_sensitive: bool = False, leave_out: tuple = ()) -> Model:
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=7)
    y = focus.values(df)
    df, y = df[y.notna()], y.dropna()
    features, out = candidates(df, focus, use_sensitive, leave_out)
    if not features:
        raise ValueError("There are no usable columns left to predict from.")
    if len(df) < 200 or (focus.kind == "share" and min(y.sum(), len(y) - y.sum()) < 25):
        raise ValueError("There are too few rows to train and test a model honestly (I need 200, with at least 25 of each outcome).")
    X = df[features].copy()
    for c in features:
        if not is_number(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), "blank").astype(str)
    share = focus.kind == "share"
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y if share else None)
    pipe = pipeline(X, features, focus.kind).fit(Xa, ya)
    if share:
        pred = pipe.predict_proba(Xb)[:, 1]
        score, base, err = float(roc_auc_score(yb, pred)), 0.5, None
    else:
        pred = pipe.predict(Xb)
        score, base, err = float(r2_score(yb, pred)), float(mean_absolute_error(yb, np.full(len(yb), ya.median()))), float(mean_absolute_error(yb, pred))
    n = min(len(Xb), 2500)
    imp = permutation_importance(pipe, Xb.iloc[:n], yb.iloc[:n], n_repeats=4, random_state=7, scoring="roc_auc" if share else "r2")
    table = pd.DataFrame({"column": features, "importance": imp.importances_mean.clip(0)}).sort_values("importance", ascending=False, ignore_index=True)
    order = np.argsort(-pred, kind="stable")
    ranked = yb.to_numpy()[order]
    tenth = np.minimum(np.arange(len(ranked)) * 10 // len(ranked), 9)
    lift = pd.Series(ranked).groupby(tenth).agg(["mean", "size"]).reset_index(names="tenth").rename(columns={"mean": "value", "size": "rows"})
    lift["group"] = [f"{i * 10}-{(i + 1) * 10}%" for i in lift["tenth"]]
    if share:
        lift["found"] = np.cumsum(pd.Series(ranked).groupby(tenth).sum().to_numpy()) / max(ranked.sum(), 1)
    defaults = {c: (float(X[c].median()) if is_number(X[c]) else X[c].mode().iloc[0]) for c in features}
    top = table.iloc[0]
    leak = top["column"] if score > 0.97 else None
    return Model(focus, pipe, features, out, score, base, err, table, lift, len(Xa), len(Xb), defaults, leak)
