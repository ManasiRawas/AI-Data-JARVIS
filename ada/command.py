"""Plain commands for the bar at the bottom of every screen: "clean it", "compare Pune and Delhi", "explore city"."""
from __future__ import annotations

import re

import pandas as pd

WORDS = {
    "Briefing": "briefing|home|start|overview", "Clean": "clean|cleaning|fix|fixes|clean up", "Explore": "explore|charts?|graphs?", "Compare": "compare|comparison",
    "Predict": "predict|prediction|predictions|forecast|model", "Root cause": "root cause", "Hand over": "hand over|handover|export|download|report|files|notebook", "Under the hood": "under the hood|how do you work|how it works",
    "Ask": "ask|questions?",
}
_IT = r"(?:\s+(?:it|this|everything|the data|my data|the table|this table|the file|this file|page|screen|view|section))*"


def _find(name: str, columns) -> str | None:
    n = re.sub(r"[\s_]+", " ", name.strip().lower())
    for c in columns:
        if re.sub(r"[\s_]+", " ", str(c).lower()) == n:
            return c
    return None


def command(text: str, views: list[str], df: pd.DataFrame) -> dict | None:
    """What screen to open, and with what. None means it is a question, not a command."""
    t = re.sub(r"[.!?]+$", "", text.strip())
    t = re.sub(r"^(hey |ok |okay )?ada[, ]+", "", t, flags=re.I)
    t = re.sub(r"^(please|can you|could you|now)\s+", "", t, flags=re.I)
    m = re.match(r"compare\s+(.+?)\s+(?:and|with|to|against|vs\.?|versus)\s+(.+)$", t, re.I)
    if m:
        a, b = (x.strip().lower() for x in m.groups())
        b = re.split(r"\s+(?:by|in|on|for)\s+", b)[0]
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]) or df[c].nunique() > 60:
                continue
            seen = {str(v).strip().lower(): str(v) for v in df[c].dropna().unique()}
            if a in seen and b in seen:
                return {"view": "Compare", "by": c, "a": seen[a], "b": seen[b]}
        return None
    m = re.match(r"(?:explore|study|look at|open|show me|show)\s+(?:the\s+)?(?:column\s+)?(.+)$", t, re.I)
    if m and (c := _find(m[1], df.columns)):
        return {"view": "Explore", "column": c}
    bare = re.sub(r"^(?:go to|go|take me to|open|show me|show|switch to|back to|start)\s+(?:the\s+)?", "", t, flags=re.I)
    for view, words in WORDS.items():
        if view in views and re.fullmatch(rf"(?:{words}){_IT}", bare, re.I):
            return {"view": view}
    return None
