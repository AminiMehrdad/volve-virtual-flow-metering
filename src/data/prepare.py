"""Leakage-aware dataset preparation with full provenance / reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.data.clean import (
    add_operating_flags,
    add_run_length_and_days_since_operating,
    apply_hours_gt_24_policy,
    apply_physical_rules,
    find_midlife_shutin_runs,
    handle_f1c_wi_rows,
    inconsistency_examples,
    summarize_inconsistencies,
    trim_pre_and_end_of_life_runs,
)
from src.data.features import (
    add_calendar_features,
    add_calendar_tplus1,
    add_column_lags_per_well,
    add_last_operating_rate,
    add_oil_lags_per_well,
    add_operating_rate_lags_per_well,
    add_rate_per_hour,
    add_well_one_hot,
    well_slug,
)
from src.data.load import filter_production_wells, load_daily_production
from src.utils.integrity import (
    dataframe_content_hash,
    ensure_raw_readonly,
    sha256_json,
    verify_raw_manifest,
)
from src.utils.io import git_commit_hash, project_root, resolve_path


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _prov_rows(df: pd.DataFrame, rule: str, reason: str) -> pd.DataFrame:
    cols = ["raw_row_id", "WELL_BORE_CODE", "DATEPRD"]
    out = df[cols].copy()
    out["rule"] = rule
    out["reason"] = reason
    return out


def prepare_dataset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    policy = cfg["shut_in_policy"]
    if not policy.get("approved", False):
        raise RuntimeError("shut_in_policy.approved must be true")

    verify_raw_manifest()
    ensure_raw_readonly(cfg["paths"]["raw_xlsx"])

    root = project_root()
    processed_dir = _ensure_dir(resolve_path(cfg["paths"]["processed_dir"]))
    outputs_dir = _ensure_dir(resolve_path(cfg["paths"]["outputs_dir"]))
    per_well_dir = _ensure_dir(processed_dir / "per_well")

    provenance: List[pd.DataFrame] = []
    card: List[Dict[str, Any]] = []

    raw = load_daily_production(cfg["paths"]["raw_xlsx"], cfg["paths"]["raw_sheet"], verify_hash=True)
    n_raw = len(raw)
    card.append({"stage": "raw_daily_sheet", "n_rows": n_raw, "notes": "immutable raw + raw_row_id"})

    prod, dropped_inj = filter_production_wells(
        raw, cfg["wells"]["production"], cfg["wells"]["excluded_injectors"]
    )
    provenance.append(
        _prov_rows(dropped_inj, "exclude_injector", "injector_well_excluded_per_manuscript")
    )
    card.append({"stage": "exclude_injectors", "n_rows": len(prod), "n_dropped": len(dropped_inj)})

    prod, excl_wi = handle_f1c_wi_rows(prod)
    if len(excl_wi):
        provenance.append(_prov_rows(excl_wi, "exclude_F1C_WI_zero", "WELL_TYPE=WI and oil=0 hrs=0"))
    # label_suspect kept rows logged as flagged (not dropped)
    suspect = prod[prod.get("label_suspect", False) == True] if "label_suspect" in prod.columns else prod.iloc[0:0]
    if len(suspect):
        provenance.append(_prov_rows(suspect, "flag_label_suspect", "F1C_WI_producing_day_kept"))
    card.append({"stage": "handle_F1C_WI", "n_rows": len(prod), "n_excluded": len(excl_wi)})

    prod = apply_physical_rules(prod)
    # physical rules only NaN negatives — log if any became NaN from negative (rare)
    card.append({"stage": "physical_rules", "n_rows": len(prod)})

    prod, hours_report, hours_detail = apply_hours_gt_24_policy(prod)
    clipped = prod[prod["hours_clipped_to_24"] == True]
    excluded_rate = prod[prod["exclude_from_rate_per_hour"] == True]
    if len(clipped):
        provenance.append(_prov_rows(clipped, "clip_hours_to_24", "24<hrs<=24.5 clipped to 24"))
    if len(excluded_rate):
        provenance.append(
            _prov_rows(excluded_rate, "flag_exclude_from_rate", "hrs>24.5 excluded from rate-per-hour")
        )
    hours_detail.to_csv(outputs_dir / "hours_gt_24.csv", index=False)
    (outputs_dir / "hours_gt_24_policy.json").write_text(json.dumps(hours_report, indent=2), encoding="utf-8")

    prod = add_operating_flags(prod)
    inconsist = summarize_inconsistencies(prod)
    inconsist.to_csv(outputs_dir / "inconsistencies.csv", index=False)
    examples = inconsistency_examples(prod, n=5)
    examples["hrs0_oil_gt0"].to_csv(outputs_dir / "inconsistency_examples_hrs0_oil_gt0.csv", index=False)
    examples["hrs_gt0_oil0"].to_csv(outputs_dir / "inconsistency_examples_hrs_gt0_oil0.csv", index=False)
    # flag inconsistencies (no fix)
    bad1 = prod[(prod["ON_STREAM_HRS"] == 0) & (prod["BORE_OIL_VOL"] > 0)]
    bad2 = prod[(prod["ON_STREAM_HRS"] > 0) & (prod["BORE_OIL_VOL"] == 0)]
    if len(bad1):
        provenance.append(_prov_rows(bad1, "flag_inconsistency", "hrs==0 and oil>0 (not fixed)"))
    if len(bad2):
        provenance.append(_prov_rows(bad2, "flag_inconsistency", "hrs>0 and oil==0 (not fixed)"))

    before_trim = {
        str(w): {"n_rows": int(len(g)), "date_min": str(g.DATEPRD.min().date()), "date_max": str(g.DATEPRD.max().date())}
        for w, g in prod.groupby("WELL_BORE_CODE")
    }
    pre_trim = prod.copy()
    prod, trimmed_log = trim_pre_and_end_of_life_runs(prod)
    trimmed_log.to_csv(outputs_dir / "trimmed_runs.csv", index=False)
    kept_ids = set(prod["raw_row_id"].tolist())
    trimmed_rows = pre_trim[~pre_trim["raw_row_id"].isin(kept_ids)].copy()
    if len(trimmed_rows):
        reasons = []
        for _, r in trimmed_rows.iterrows():
            reason = "trimmed_pre_or_eol"
            for _, log in trimmed_log.iterrows():
                if (
                    r["WELL_BORE_CODE"] == log["WELL_BORE_CODE"]
                    and pd.Timestamp(log["start_date"]) <= pd.Timestamp(r["DATEPRD"]) <= pd.Timestamp(log["end_date"])
                ):
                    reason = str(log["reason"])
                    break
            reasons.append(reason)
        trp = _prov_rows(trimmed_rows, "trim_pre_or_end_of_life", "")
        trp["reason"] = reasons
        provenance.append(trp)

    after_trim = {
        str(w): {"n_rows": int(len(g)), "date_min": str(g.DATEPRD.min().date()), "date_max": str(g.DATEPRD.max().date())}
        for w, g in prod.groupby("WELL_BORE_CODE")
    }
    card.append({"stage": "after_trim", "n_rows": len(prod), "before_trim_per_well": before_trim, "after_trim_per_well": after_trim})

    midlife = find_midlife_shutin_runs(prod, min_days=int(policy.get("long_shutin_run_days", 30)))
    midlife.to_csv(outputs_dir / "midlife_shutin_runs.csv", index=False)

    prod = add_run_length_and_days_since_operating(prod)
    prod = add_rate_per_hour(prod)
    prod = add_last_operating_rate(prod)
    prod = add_calendar_features(prod)
    prod = add_calendar_tplus1(prod)

    oil_lags = cfg["tasks"]["A_vfm"]["variants"]["A2_sensors_plus_oil_lags"]["oil_lags"]
    prod, _ = add_oil_lags_per_well(prod, oil_lags)
    rate_lags = cfg["tasks"]["B_forecast"]["rate_lags"]
    prod, _ = add_operating_rate_lags_per_well(prod, rate_lags)
    sensor_cols = cfg["features"]["sensor_ops"]
    sensor_lags = cfg["tasks"]["B_forecast"]["sensor_lags"]
    prod, _ = add_column_lags_per_well(prod, sensor_cols, sensor_lags, task="B")
    prod = add_well_one_hot(prod, cfg["wells"]["production"], enabled=True)

    # NO target imputation. Sensor NaNs left as NaN (models dropna at fit time).
    # If future causal input imputation is added, each cell must get an indicator column.

    excl_wi.to_csv(outputs_dir / "exclusions.csv", index=False)
    pooled_path = processed_dir / "daily_processed.csv"
    prod.to_csv(pooled_path, index=False)
    for well, g in prod.groupby("WELL_BORE_CODE"):
        g.to_csv(per_well_dir / f"{well_slug(str(well))}.csv", index=False)

    prov_df = pd.concat(provenance, ignore_index=True) if provenance else pd.DataFrame(
        columns=["raw_row_id", "WELL_BORE_CODE", "DATEPRD", "rule", "reason"]
    )
    prov_path = outputs_dir / "PROVENANCE.csv"
    prov_df.to_csv(prov_path, index=False)

    n_dropped = int((prov_df["rule"].isin(["exclude_injector", "exclude_F1C_WI_zero", "trim_pre_or_end_of_life"])).sum())
    # Note: flags/clips are not drops
    n_kept = len(prod)
    # reconcile: raw = kept + dropped(unique raw_row_id for drop rules)
    dropped_ids = set(
        prov_df.loc[
            prov_df["rule"].isin(["exclude_injector", "exclude_F1C_WI_zero", "trim_pre_or_end_of_life"]),
            "raw_row_id",
        ].tolist()
    )
    reconciliation = {
        "n_raw": n_raw,
        "n_kept": n_kept,
        "n_dropped_unique": len(dropped_ids),
        "n_raw_equals_kept_plus_dropped": n_raw == n_kept + len(dropped_ids),
        "breakdown": {
            "exclude_injector": int((prov_df.rule == "exclude_injector").sum()),
            "exclude_F1C_WI_zero": int((prov_df.rule == "exclude_F1C_WI_zero").sum()),
            "trim_pre_or_end_of_life": int((prov_df.rule == "trim_pre_or_end_of_life").sum()),
            "flag_label_suspect": int((prov_df.rule == "flag_label_suspect").sum()),
            "clip_hours_to_24": int((prov_df.rule == "clip_hours_to_24").sum()),
            "flag_exclude_from_rate": int((prov_df.rule == "flag_exclude_from_rate").sum()),
            "flag_inconsistency": int((prov_df.rule == "flag_inconsistency").sum()),
        },
    }
    if not reconciliation["n_raw_equals_kept_plus_dropped"]:
        # print diagnostic but still write — may fail verify if logic wrong
        reconciliation["delta"] = n_raw - (n_kept + len(dropped_ids))

    content_hash = dataframe_content_hash(
        prod, cols=["raw_row_id", "WELL_BORE_CODE", "DATEPRD", "BORE_OIL_VOL", "ON_STREAM_HRS", "rate_per_hour"]
    )
    meta = {
        "n_rows_processed": n_kept,
        "reconciliation": reconciliation,
        "hours_gt_24_policy": hours_report,
        "before_trim_per_well": before_trim,
        "after_trim_per_well": after_trim,
        "processed_content_hash": content_hash,
        "config_hash": sha256_json(cfg),
        "git_commit": git_commit_hash(),
        "split_status": "apply via configs/splits.yaml chosen C_73_9_18",
        "policy": {
            "no_synthetic_rows": True,
            "no_target_imputation": True,
            "inputs_never_edited_using_target": True,
        },
    }
    (processed_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    (outputs_dir / "RECONCILIATION.json").write_text(json.dumps(reconciliation, indent=2), encoding="utf-8")

    data_card = {
        "stages": card,
        "reconciliation": reconciliation,
        "hours_gt_24_policy": hours_report,
        "before_trim_per_well": before_trim,
        "after_trim_per_well": after_trim,
        "midlife_shutin_runs": midlife.to_dict(orient="records") if len(midlife) else [],
        "exclusions": excl_wi.to_dict(orient="records") if len(excl_wi) else [],
    }
    (processed_dir / "data_card.json").write_text(json.dumps(data_card, indent=2, default=str), encoding="utf-8")
    _write_data_card_md(root / "docs" / "DATA_CARD.md", data_card, meta)
    return data_card


def _write_data_card_md(path: Path, data_card: Dict[str, Any], meta: Dict[str, Any]) -> None:
    rec = data_card["reconciliation"]
    lines = [
        "# Data Card",
        "",
        "## Reconciliation",
        "",
        f"- raw rows: **{rec['n_raw']}**",
        f"- kept rows: **{rec['n_kept']}**",
        f"- dropped unique: **{rec['n_dropped_unique']}**",
        f"- raw == kept + dropped: **{rec['n_raw_equals_kept_plus_dropped']}**",
        "",
        "```json",
        json.dumps(rec, indent=2),
        "```",
        "",
        f"processed_content_hash: `{meta['processed_content_hash']}`",
        "",
        "See `outputs/PROVENANCE.csv`.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
