"""
Causal cleaning, shut-in flags, hours>24 policy, and pre/end-of-life trimming.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def apply_physical_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Negatives -> NaN. No future-based imputation."""
    out = df.copy()
    for col in ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL", "ON_STREAM_HRS"]:
        if col in out.columns:
            out.loc[out[col] < 0, col] = np.nan
    return out


def handle_f1c_wi_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    F-1 C WELL_TYPE=WI handling:
    - 2014-04-07 (oil=0, hrs=0): exclude
    - 2014-07-07 (oil>0, producing neighbors): KEEP, set label_suspect=True
      (do not put in exclusions.csv)
    """
    out = df.copy()
    if "label_suspect" not in out.columns:
        out["label_suspect"] = False

    wi = (out["WELL_BORE_CODE"] == "NO 15/9-F-1 C") & (out["WELL_TYPE"] == "WI")
    excl_mask = wi & (out["BORE_OIL_VOL"].fillna(0) == 0) & (out["ON_STREAM_HRS"].fillna(0) == 0)
    keep_suspect_mask = wi & ~excl_mask

    keep_cols = [c for c in ["raw_row_id", "WELL_BORE_CODE", "DATEPRD", "WELL_TYPE", "ON_STREAM_HRS", "BORE_OIL_VOL"] if c in out.columns]
    excluded = out.loc[excl_mask, keep_cols].copy()
    excluded["reason"] = "F-1C_WELL_TYPE_WI_zero"

    out.loc[keep_suspect_mask, "label_suspect"] = True
    # Treat kept suspect row as production for downstream flags
    out.loc[keep_suspect_mask, "WELL_TYPE"] = "OP"

    kept = out.loc[~excl_mask].copy()
    return kept, excluded


def apply_hours_gt_24_policy(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """
    ON_STREAM_HRS > 24 is a data error.
    - 24 < hrs <= 24.5: clip to 24 and flag hours_clipped_to_24
    - hrs > 24.5: exclude from rate-per-hour (no clip of the raw hours value used for exclusion flag)
    Never silent.
    """
    out = df.copy()
    hrs = out["ON_STREAM_HRS"].astype(float)
    gt24 = hrs > 24
    out["hours_gt_24"] = gt24
    out["hours_clipped_to_24"] = False
    out["exclude_from_rate_per_hour"] = False

    detail = out.loc[
        gt24, ["WELL_BORE_CODE", "DATEPRD", "ON_STREAM_HRS", "BORE_OIL_VOL"]
    ].sort_values(["ON_STREAM_HRS", "WELL_BORE_CODE", "DATEPRD"])

    clip_mask = (hrs > 24) & (hrs <= 24.5)
    excl_mask = hrs > 24.5

    out.loc[clip_mask, "ON_STREAM_HRS"] = 24.0
    out.loc[clip_mask, "hours_clipped_to_24"] = True
    out.loc[excl_mask, "exclude_from_rate_per_hour"] = True

    report = {
        "n_hours_gt_24": int(gt24.sum()),
        "n_clipped_24_lt_hrs_le_24_5": int(clip_mask.sum()),
        "n_excluded_hrs_gt_24_5": int(excl_mask.sum()),
        "unique_values_before_policy": sorted({float(v) for v in hrs[gt24].tolist()}),
        "policy_applied": "clip_(24,24.5]_exclude_>24.5",
    }
    return out, report, detail


def add_operating_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    hrs = out["ON_STREAM_HRS"].astype(float)
    out["is_shutin"] = hrs.fillna(0).eq(0)
    out["is_partial"] = hrs.gt(0) & hrs.lt(24)
    out["is_operating"] = hrs.gt(0)
    out["is_full_day"] = hrs.ge(24)
    return out


def add_run_length_and_days_since_operating(
    df: pd.DataFrame,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.DataFrame:
    """run_length on shut-in runs; days_since_last_operating causal within well."""
    out = df.sort_values([well_col, date_col]).copy()
    run_lengths: List[int] = []
    days_since: List[int] = []

    for _, g in out.groupby(well_col, sort=False):
        shut = g["is_shutin"].to_numpy()
        rl = np.zeros(len(g), dtype=int)
        ds = np.zeros(len(g), dtype=int)
        seen_operating = False
        i = 0
        while i < len(g):
            if not shut[i]:
                seen_operating = True
                rl[i] = 0
                ds[i] = 0
                i += 1
                continue
            j = i
            while j < len(g) and shut[j]:
                j += 1
            length = j - i
            for k, idx in enumerate(range(i, j)):
                rl[idx] = length
                ds[idx] = k + 1
            i = j
        run_lengths.extend(rl.tolist())
        days_since.extend(ds.tolist())

    out["run_length"] = run_lengths
    out["days_since_last_operating"] = days_since
    return out


def trim_pre_and_end_of_life_runs(
    df: pd.DataFrame,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove leading zero-production (hrs==0) runs and trailing end-of-life (hrs==0) runs.
    Mid-life shut-ins are kept.
    Returns (trimmed_df, trimmed_runs_log).
    """
    parts = []
    logs = []
    for well, g in df.sort_values([well_col, date_col]).groupby(well_col, sort=False):
        g = g.reset_index(drop=True)
        shut = g["is_shutin"].to_numpy()
        n = len(g)
        # leading
        lead_end = 0
        while lead_end < n and shut[lead_end]:
            lead_end += 1
        # trailing
        trail_start = n
        while trail_start > lead_end and shut[trail_start - 1]:
            trail_start -= 1

        if lead_end > 0:
            logs.append(
                {
                    "WELL_BORE_CODE": well,
                    "start_date": g.loc[0, date_col],
                    "end_date": g.loc[lead_end - 1, date_col],
                    "length_days": int(lead_end),
                    "reason": "pre_production",
                    "verified_no_production_before": True,
                    "well_record_start_before_trim": g.loc[0, date_col],
                    "well_record_end_before_trim": g.loc[n - 1, date_col],
                }
            )
        if trail_start < n:
            # end-of-life check: run reaches the last record date
            reaches_end = trail_start + (n - trail_start) == n
            logs.append(
                {
                    "WELL_BORE_CODE": well,
                    "start_date": g.loc[trail_start, date_col],
                    "end_date": g.loc[n - 1, date_col],
                    "length_days": int(n - trail_start),
                    "reason": "end_of_life",
                    "verified_no_production_afterwards": bool(reaches_end),
                    "well_record_start_before_trim": g.loc[0, date_col],
                    "well_record_end_before_trim": g.loc[n - 1, date_col],
                }
            )

        kept = g.iloc[lead_end:trail_start].copy()
        parts.append(kept)

    trimmed = pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()
    log_df = pd.DataFrame(logs)
    return trimmed, log_df


def find_midlife_shutin_runs(
    df: pd.DataFrame,
    min_days: int = 30,
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> pd.DataFrame:
    """Shut-in runs that are neither leading nor trailing (mid-life only)."""
    records = []
    for well, g in df.sort_values([well_col, date_col]).groupby(well_col, sort=False):
        g = g.reset_index(drop=True)
        shut = g["is_shutin"].to_numpy()
        n = len(g)
        i = 0
        while i < n:
            if not shut[i]:
                i += 1
                continue
            j = i
            while j < n and shut[j]:
                j += 1
            length = j - i
            is_leading = i == 0
            is_trailing = j == n
            if (not is_leading) and (not is_trailing) and length > min_days:
                records.append(
                    {
                        "WELL_BORE_CODE": well,
                        "start_date": g.loc[i, date_col],
                        "end_date": g.loc[j - 1, date_col],
                        "length_days": length,
                        "position": "mid_life",
                    }
                )
            i = j
    return pd.DataFrame(records)


def summarize_inconsistencies(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well, g in df.groupby("WELL_BORE_CODE"):
        rows.append(
            {
                "WELL_BORE_CODE": well,
                "n_rows": len(g),
                "hrs0_oil_gt0": int(((g["ON_STREAM_HRS"] == 0) & (g["BORE_OIL_VOL"] > 0)).sum()),
                "hrs_gt0_oil0": int(((g["ON_STREAM_HRS"] > 0) & (g["BORE_OIL_VOL"] == 0)).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("WELL_BORE_CODE")


def inconsistency_examples(df: pd.DataFrame, n: int = 5) -> Dict[str, pd.DataFrame]:
    cols = [
        "WELL_BORE_CODE",
        "DATEPRD",
        "ON_STREAM_HRS",
        "BORE_OIL_VOL",
        "AVG_CHOKE_SIZE_P",
        "BORE_GAS_VOL",
        "BORE_WAT_VOL",
    ]
    a = df[(df["ON_STREAM_HRS"] == 0) & (df["BORE_OIL_VOL"] > 0)][cols]
    b = df[(df["ON_STREAM_HRS"] > 0) & (df["BORE_OIL_VOL"] == 0)][cols]
    return {
        "hrs0_oil_gt0": a.head(n).copy(),
        "hrs_gt0_oil0": b.head(n).copy(),
        "n_hrs0_oil_gt0": int(len(a)),
        "n_hrs_gt0_oil0": int(len(b)),
    }
