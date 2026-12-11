"""Load Volve daily production data from Excel with integrity checks."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from src.utils.integrity import verify_raw_manifest
from src.utils.io import resolve_path


REQUIRED_COLUMNS: Sequence[str] = (
    "DATEPRD",
    "WELL_BORE_CODE",
    "NPD_WELL_BORE_NAME",
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "FLOW_KIND",
    "WELL_TYPE",
)


def load_daily_production(
    xlsx_relpath: str,
    sheet: str = "Daily Production Data",
    verify_hash: bool = True,
) -> pd.DataFrame:
    if verify_hash:
        verify_raw_manifest()
    path = resolve_path(xlsx_relpath)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path, sheet_name=sheet)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])
    # Stable raw provenance id = original Excel row order (0-based within sheet body)
    df.insert(0, "raw_row_id", range(len(df)))
    return df


def filter_production_wells(
    df: pd.DataFrame,
    production_wells: Sequence[str],
    excluded_injectors: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Keep only the 5 manuscript production wells; exclude injectors.
    Returns (kept, dropped_injector_rows).
    """
    inj_mask = df["WELL_BORE_CODE"].isin(list(excluded_injectors))
    dropped = df.loc[inj_mask].copy()
    dropped["rule"] = "exclude_injector"
    dropped["reason"] = dropped["WELL_BORE_CODE"].astype(str)

    out = df.loc[~inj_mask].copy()
    out = out[out["WELL_BORE_CODE"].isin(list(production_wells))].copy()
    expected = set(production_wells)
    found = set(out["WELL_BORE_CODE"].unique())
    if found != expected:
        raise ValueError(f"Well set mismatch. expected={sorted(expected)} found={sorted(found)}")
    out = out.sort_values(["WELL_BORE_CODE", "DATEPRD"]).reset_index(drop=True)
    return out, dropped
