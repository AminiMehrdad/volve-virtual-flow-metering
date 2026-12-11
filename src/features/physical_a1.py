"""
Physically motivated Task A1 feature transforms (sensor-only VFM).

Same-day sensors are allowed for Task A (reconstruction / virtual metering).
No oil/gas/water volumes. No future information.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

A1_BASE_SENSORS = [
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
]

# Rationale for every engineered feature (documentation / report).
PHYSICAL_FEATURE_RATIONALE: Dict[str, str] = {
    "choke_opening_frac": (
        "Choke size reported as percent; normalize to [0,1] opening fraction for orifice-style models."
    ),
    "hours_frac": (
        "Fraction of day on stream; oil volume scales with producing hours for a given instantaneous rate."
    ),
    "P_bh_minus_whp": (
        "Approximate drawdown / hydrostatic+friction column: P_downhole - P_wellhead. "
        "Related to multiphase flow friction and liquid holdup."
    ),
    "P_whp_plus_dp_tubing": (
        "Consistency check / reconstructive sum WHP + tubing DP; often tracks bottomhole pressure."
    ),
    "P_recon_error": (
        "AVG_DOWNHOLE_PRESSURE - (AVG_WHP_P + AVG_DP_TUBING); large |error| flags sensor inconsistency."
    ),
    "temp_dh_minus_wh": (
        "Thermal gradient proxy between downhole and wellhead; related to flow and heat transfer."
    ),
    "whp_over_choke": (
        "Wellhead pressure normalized by choke opening; reduces collinearity of pressure with choke setting."
    ),
    "dp_choke_over_choke": (
        "Choke differential pressure per unit opening; related to choke flow coefficient."
    ),
    "orifice_proxy": (
        "Classic choke/orifice proxy: opening_frac * sqrt(max(DP_CHOKE_SIZE, 0)). "
        "Gas/liquid rate often scales with choke area and sqrt(ΔP)."
    ),
    "orifice_proxy_whp": (
        "Alternate orifice proxy using WHP when DP_CHOKE is near-collinear with WHP (Volve corr≈0.98)."
    ),
    "log1p_choke": (
        "Log choke size to compress the 0–100% scale and stabilize linear models."
    ),
    "log1p_dp_choke": (
        "Log choke ΔP; flow often nonlinear in differential pressure."
    ),
    "whp_times_choke_frac": (
        "Simple interaction: pressure × opening; captures joint effect without claiming full physics."
    ),
    "dh_pressure_zero_flag": (
        "Artifact indicator: downhole pressure reported as ≤0 while well is operating (sensor offline/fault)."
    ),
    "dh_temp_zero_flag": (
        "Artifact indicator: downhole temperature ≤0 while operating."
    ),
}


def add_physical_a1_features(df: pd.DataFrame, eps: float = 1.0) -> pd.DataFrame:
    """
    Add physical A1 features. Operates on a copy. Does not use fluid volumes or oil lags.
    """
    out = df.copy()
    whp = out["AVG_WHP_P"].astype(float)
    wHt = out["AVG_WHT_P"].astype(float)
    choke = out["AVG_CHOKE_SIZE_P"].astype(float)
    dp_tub = out["AVG_DP_TUBING"].astype(float)
    dp_choke = out["DP_CHOKE_SIZE"].astype(float)
    pbh = out["AVG_DOWNHOLE_PRESSURE"].astype(float)
    tbh = out["AVG_DOWNHOLE_TEMPERATURE"].astype(float)
    hrs = out["ON_STREAM_HRS"].astype(float)

    out["choke_opening_frac"] = choke / 100.0
    out["hours_frac"] = hrs / 24.0
    out["P_bh_minus_whp"] = pbh - whp
    out["P_whp_plus_dp_tubing"] = whp + dp_tub
    out["P_recon_error"] = pbh - (whp + dp_tub)
    out["temp_dh_minus_wh"] = tbh - wHt
    out["whp_over_choke"] = whp / (choke + eps)
    out["dp_choke_over_choke"] = dp_choke / (choke + eps)
    out["orifice_proxy"] = out["choke_opening_frac"] * np.sqrt(np.clip(dp_choke, 0, None))
    out["orifice_proxy_whp"] = out["choke_opening_frac"] * np.sqrt(np.clip(whp, 0, None))
    out["log1p_choke"] = np.log1p(np.clip(choke, 0, None))
    out["log1p_dp_choke"] = np.log1p(np.clip(dp_choke, 0, None))
    out["whp_times_choke_frac"] = whp * out["choke_opening_frac"]
    out["dh_pressure_zero_flag"] = ((pbh <= 0) & out["is_operating"]).astype(float)
    out["dh_temp_zero_flag"] = ((tbh <= 0) & out["is_operating"]).astype(float)
    return out


def physical_feature_names() -> List[str]:
    return list(PHYSICAL_FEATURE_RATIONALE.keys())


def a1_feature_sets() -> Dict[str, List[str]]:
    """Named feature sets for experiments (no automatic dropping of base sensors)."""
    phys = physical_feature_names()
    return {
        "A1_base_sensors": list(A1_BASE_SENSORS),
        "A1_base_plus_physical": list(A1_BASE_SENSORS) + phys,
        "A1_physical_compact": [
            "ON_STREAM_HRS",
            "hours_frac",
            "AVG_WHP_P",
            "AVG_WHT_P",
            "AVG_CHOKE_SIZE_P",
            "choke_opening_frac",
            "DP_CHOKE_SIZE",
            "orifice_proxy",
            "AVG_DOWNHOLE_PRESSURE",
            "AVG_DOWNHOLE_TEMPERATURE",
            "P_bh_minus_whp",
            "temp_dh_minus_wh",
            "AVG_DP_TUBING",
            "P_recon_error",
            "dh_pressure_zero_flag",
            "dh_temp_zero_flag",
        ],
    }


def assert_no_forbidden_columns(cols: List[str]) -> None:
    forbidden = ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL", "oil_gas_ratio"]
    for c in cols:
        if c in forbidden or c.startswith("BORE_OIL_VOL_lag"):
            raise AssertionError(f"Forbidden A1 column in feature set: {c}")
