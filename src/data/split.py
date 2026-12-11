"""Chronological per-well splits and LOWO folds. No shuffling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Sequence, Tuple

import pandas as pd


@dataclass
class SplitBounds:
    well: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    n_train: int
    n_val: int
    n_test: int


def chronological_split_per_well(
    df: pd.DataFrame,
    ratios: Dict[str, float],
    well_col: str = "WELL_BORE_CODE",
    date_col: str = "DATEPRD",
) -> Tuple[pd.DataFrame, List[SplitBounds]]:
    """
    Assign split labels in time order within each well.
    ratios must sum to 1.0 (train/val/test).
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    if ratios.get("train", 0) <= 0 or ratios.get("test", 0) <= 0:
        raise ValueError("train and test ratios must be > 0")

    parts = []
    bounds: List[SplitBounds] = []
    for well, g in df.sort_values([well_col, date_col]).groupby(well_col, sort=False):
        g = g.copy().reset_index(drop=True)
        n = len(g)
        n_train = int(n * ratios["train"])
        n_val = int(n * ratios["val"])
        n_test = n - n_train - n_val
        if min(n_train, n_test) <= 0:
            raise ValueError(f"Well {well} too small for split: n={n}")
        labels = (
            ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        )
        g["split"] = labels
        parts.append(g)
        tr, va, te = g[g.split == "train"], g[g.split == "val"], g[g.split == "test"]
        bounds.append(
            SplitBounds(
                well=str(well),
                train_start=str(tr[date_col].min().date()),
                train_end=str(tr[date_col].max().date()),
                val_start=str(va[date_col].min().date()) if len(va) else "",
                val_end=str(va[date_col].max().date()) if len(va) else "",
                test_start=str(te[date_col].min().date()),
                test_end=str(te[date_col].max().date()),
                n_train=len(tr),
                n_val=len(va),
                n_test=len(te),
            )
        )
    out = pd.concat(parts, ignore_index=True)
    return out, bounds


def iter_lowo_folds(wells: Sequence[str]) -> Iterator[Tuple[str, List[str]]]:
    """Yield (held_out_well, train_wells)."""
    wells = list(wells)
    for held in wells:
        train = [w for w in wells if w != held]
        yield held, train
