"""Minimal markdown table helper (no tabulate dependency)."""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df is None or len(df) == 0:
        return "_empty_"
    cols: List[str] = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("nan" if pd.isna(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
