"""
Leakage assertions for Task A (VFM) and Task B (1-day forecast).

Each engineered feature must declare a provenance record:
  - source_columns
  - allowed_offset_days relative to the prediction timestamp
  - task

For Task B predicting y[t+1], a feature may only use information with time <= t
(except calendar features of t+1, which are known in advance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class FeatureProvenance:
    name: str
    task: str  # "A" or "B"
    source_columns: Sequence[str]
    # Relative to prediction time t_pred:
    #   0 = same day as t_pred
    #  -k = k days before t_pred
    # For Task B, t_pred = t+1, so same-day sensors at t+1 are forbidden (offset 0 on sensors).
    max_allowed_offset: int
    is_calendar_known_in_advance: bool = False


class LeakageError(AssertionError):
    pass


def assert_task_b_no_future_sensors(provenances: Iterable[FeatureProvenance]) -> None:
    """Sensors/fluids for Task B must have max_allowed_offset <= -1 (i.e., <= t when predicting t+1)."""
    bad: List[str] = []
    for p in provenances:
        if p.task != "B":
            continue
        if p.is_calendar_known_in_advance:
            continue
        if p.max_allowed_offset > -1:
            bad.append(f"{p.name} (max_offset={p.max_allowed_offset})")
    if bad:
        raise LeakageError(
            "Task B features use information at/after forecast time: " + ", ".join(bad)
        )


def assert_no_same_day_target_as_feature(
    feature_names: Iterable[str], target_name: str = "BORE_OIL_VOL"
) -> None:
    """Target at the prediction day must not appear as an input feature."""
    forbidden = {target_name, f"{target_name}_t", f"{target_name}_lag0"}
    hits = [n for n in feature_names if n in forbidden]
    if hits:
        raise LeakageError(f"Target leaked into features: {hits}")


def assert_lags_are_per_well(lag_builder_uses_groupby_well: bool) -> None:
    if not lag_builder_uses_groupby_well:
        raise LeakageError("Lag features must be built with a per-well groupby")
