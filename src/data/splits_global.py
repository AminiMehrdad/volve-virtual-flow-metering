"""Global calendar train/val/test cutoffs shared by all wells."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


def assign_global_split(
    df: pd.DataFrame,
    train_end: str,
    val_end: str,
    date_col: str = "DATEPRD",
) -> pd.DataFrame:
    """
    train: date <= train_end
    val:   train_end < date <= val_end
    test:  date > val_end
    """
    out = df.copy()
    d = pd.to_datetime(out[date_col])
    te = pd.Timestamp(train_end)
    ve = pd.Timestamp(val_end)
    if not (te < ve):
        raise ValueError("train_end must be < val_end")
    split = pd.Series("test", index=out.index)
    split[d <= te] = "train"
    split[(d > te) & (d <= ve)] = "val"
    out["split"] = split
    return out


def per_well_split_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well, g in df.groupby("WELL_BORE_CODE"):
        rec: Dict[str, Any] = {"WELL_BORE_CODE": well, "n_total": len(g)}
        for sp in ["train", "val", "test"]:
            gs = g[g["split"] == sp]
            rec[f"n_{sp}"] = int(len(gs))
            rec[f"{sp}_min"] = str(gs["DATEPRD"].min().date()) if len(gs) else None
            rec[f"{sp}_max"] = str(gs["DATEPRD"].max().date()) if len(gs) else None
            # operating / rate-eligible
            if "is_operating" in g.columns:
                rec[f"n_{sp}_operating"] = int(gs["is_operating"].sum()) if len(gs) else 0
            if "exclude_from_rate_per_hour" in g.columns and "rate_per_hour" in g.columns:
                elig = gs["is_operating"] & ~gs["exclude_from_rate_per_hour"] & gs["rate_per_hour"].notna()
                rec[f"n_{sp}_rate_eligible"] = int(elig.sum()) if len(gs) else 0
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("WELL_BORE_CODE")


def evaluate_candidate(
    df: pd.DataFrame,
    name: str,
    train_end: str,
    val_end: str,
    min_per_split: int = 30,
) -> Dict[str, Any]:
    assigned = assign_global_split(df, train_end, val_end)
    counts = per_well_split_counts(assigned)
    ok = True
    problems = []
    for _, r in counts.iterrows():
        for sp in ["train", "val", "test"]:
            n = int(r[f"n_{sp}"])
            if n < min_per_split:
                ok = False
                problems.append(f"{r['WELL_BORE_CODE']} {sp}={n} < {min_per_split}")
    return {
        "name": name,
        "train_end": train_end,
        "val_end": val_end,
        "definition": {
            "train": f"DATEPRD <= {train_end}",
            "val": f"{train_end} < DATEPRD <= {val_end}",
            "test": f"DATEPRD > {val_end}",
        },
        "meets_min_per_split": ok,
        "min_per_split": min_per_split,
        "problems": problems,
        "counts": counts.to_dict(orient="records"),
        "pooled": {
            "n_train": int((assigned.split == "train").sum()),
            "n_val": int((assigned.split == "val").sum()),
            "n_test": int((assigned.split == "test").sum()),
        },
    }


def propose_candidates(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Propose global cutoffs so every well (esp. F-14 and late-start F-1 C) has data in each split.

    After trim, approximate spans:
      F-1 C is the shortest / latest-start / earliest-end constraint.
    Candidates use different train/val/test balances inside the common active window.
    """
    # Infer constraint from data
    starts = df.groupby("WELL_BORE_CODE")["DATEPRD"].min()
    ends = df.groupby("WELL_BORE_CODE")["DATEPRD"].max()
    latest_start = pd.Timestamp(starts.max())
    earliest_end = pd.Timestamp(ends.min())

    # Names encode actual pooled percentages (not nominal 70/15/15).
    candidates = [
        {
            "name": "A_78_9_13",
            "train_end": "2015-06-30",
            "val_end": "2015-11-30",
            "rationale": (
                f"Pooled ~78/9/13. Train through 2015-06-30. "
                f"latest_start={latest_start.date()}, earliest_end={earliest_end.date()}."
            ),
        },
        {
            "name": "B_83_5_11",
            "train_end": "2015-09-30",
            "val_end": "2015-12-31",
            "rationale": "Pooled ~83/5/11. Longest train; shortest validation.",
        },
        {
            "name": "C_73_9_18",
            "train_end": "2015-03-31",
            "val_end": "2015-08-31",
            "rationale": "Pooled ~73/9/18. More test days for short wells (F-1 C). CHOSEN.",
        },
    ]

    out = []
    for c in candidates:
        ev = evaluate_candidate(df, c["name"], c["train_end"], c["val_end"], min_per_split=30)
        ev["rationale"] = c["rationale"]
        out.append(ev)
    return out
