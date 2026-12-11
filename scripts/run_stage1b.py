#!/usr/bin/env python3
"""Stage 1b diagnostics. Validation is not used to choose a target, a reference, or an epoch."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.gap_impute import (
    causal_imputed_window,
    classify_missing_date,
    gap_train_samples,
    missing_date_rows,
)
from src.data.load import load_daily_production
from src.data.model_images import (
    PRIMARY_ARM,
    build_tensors,
    fit_imaging,
    load_panel_for_models,
)
from src.features.physical_a1 import A1_BASE_SENSORS
from src.train.common_row_baselines import prediction_bundle
from src.train.decision_gate import evaluate_gate
from src.train.metric_policy import (
    block_bootstrap_mean_ci,
    choose_lowest,
    split_error_row,
    debiased_r2,
    format_skill,
    macro_wape,
    nmae,
    paired_abs_diff,
    per_well_scores,
    r2_score,
    skill,
    wape,
    win_loss,
)
from src.train.stage1_primary import refuse_forbidden
from src.train.stage1b import (
    NETWORKS,
    chronological_masks,
    extrapolation_table,
    fold_slices,
    run_protocol,
    save_extrapolation_figure,
    save_learning_curves,
    save_prediction_series,
    scale_arrangement,
    subset_tensors,
    to_oil,
    training_target,
    well_means,
    window_matrix,
)
from src.utils.io import load_yaml, require_git_state, save_json


def _xgb(seed: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=int(seed),
        n_jobs=1,
    )


def _fit_model(kind: str, x_train, y_train, seed: int):
    if kind == "linear":
        model = LinearRegression()
    elif kind == "ridge":
        model = Ridge(alpha=1.0)
    elif kind == "xgboost":
        model = _xgb(seed)
    else:
        raise KeyError(kind)
    model.fit(x_train, y_train)
    return model


def _fit_predict(kind: str, x_train, y_train, x_eval, seed: int) -> np.ndarray:
    model = _fit_model(kind, x_train, y_train, seed)
    return np.asarray(model.predict(x_eval), dtype=float).ravel()


def _fit_predict_splits(kind: str, x_train, y_train, matrices: dict, seed: int) -> dict:
    model = _fit_model(kind, x_train, y_train, seed)
    return {split: np.asarray(model.predict(block), dtype=float).ravel() for split, block in matrices.items()}


def _masked_design(batch) -> np.ndarray:
    n, t, _ = batch.sequence_vectors.shape
    missing = np.zeros((n, t, 1), dtype=float)
    packed = np.concatenate([batch.sequence_vectors, batch.context_flags, missing], axis=-1)
    return packed.reshape(n, -1)


def _md(frame: pd.DataFrame, cols: list[str]) -> str:
    show = frame[cols].copy()
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = []
    for row in show.itertuples(index=False, name=None):
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append("" if not np.isfinite(value) else f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *lines])


def _eligible(batch, means: dict):
    mask = np.array([str(w) in means for w in batch.wells])
    return subset_tensors(batch, mask) if mask.any() else batch


def _fold_network_scores(batch, panel, mode: str, config: dict, ckpt: Path, target: str) -> list[dict]:
    folds = fold_slices(batch.dates, int(config["n_folds"]), float(config["first_cut_fraction"]))
    rows = []
    for fold in folds:
        means = well_means(panel, fold["train_date_max"])
        fit = subset_tensors(batch, fold["train_mask"])
        pred = _eligible(subset_tensors(batch, fold["pred_mask"]), means)
        y_fit = training_target(fit.y_oil, fit.wells, mode, means)
        for name in NETWORKS:
            path = ckpt / f"{target}_fold{fold['fold']}_{name}.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
                print("skip", path.name, flush=True)
                continue
            started = time.perf_counter()
            result = run_protocol(name, fit, y_fit, pred, config, seed=int(config["seeds"][0]))
            oil = to_oil(result["predictions"], pred.wells, mode, means)
            record = {
                "target": target,
                "model": name,
                "fold": int(fold["fold"]),
                "macro_wape": macro_wape(pred.y_oil, oil, pred.wells),
                "n_pred": len(pred),
                "train_date_max": fold["train_date_max"],
                "pred_date_min": fold["pred_date_min"],
                "pred_date_max": fold["pred_date_max"],
                "best_epoch": result["best_epoch"],
                "seconds": time.perf_counter() - started,
            }
            path.write_text(json.dumps(record))
            rows.append(record)
            print(f"{target} fold {fold['fold']} {name} WAPE {record['macro_wape']:.4f} {record['seconds']:.1f}s", flush=True)
    return rows


def _multiseed(batch, val, mode, means, config, ckpt: Path, tag: str, test_batch=None) -> dict:
    y_fit = training_target(batch.y_oil, batch.wells, mode, means)
    y_audit = training_target(val.y_oil, val.wells, mode, means)
    out = {}
    for name in NETWORKS:
        preds, train_preds, test_preds = [], [], []
        history = None
        for seed in config["seeds"]:
            path = ckpt / f"{tag}_{name}_seed{seed}.npz"
            hist_path = ckpt / f"{tag}_{name}_seed{seed}_history.json"
            if path.exists():
                saved = np.load(path)
                if "train_predictions" in saved.files and "test_predictions" in saved.files:
                    preds.append(saved["predictions"])
                    train_preds.append(saved["train_predictions"])
                    test_preds.append(saved["test_predictions"])
                    if seed == config["seeds"][0] and hist_path.exists():
                        history = json.loads(hist_path.read_text())
                    print("skip", path.name, flush=True)
                    continue
            started = time.perf_counter()
            audit_b = val if seed == config["seeds"][0] else None
            audit_y = y_audit if seed == config["seeds"][0] else None
            extras = [batch] if test_batch is None else [batch, test_batch]
            result = run_protocol(
                name, batch, y_fit, val, config, seed=int(seed),
                audit_batch=audit_b, audit_y=audit_y, extra_batches=extras,
            )
            oil = to_oil(result["predictions"], val.wells, mode, means)
            train_oil = to_oil(result["extra_predictions"][0], batch.wells, mode, means)
            test_oil = (
                to_oil(result["extra_predictions"][1], test_batch.wells, mode, means)
                if test_batch is not None
                else np.zeros((0,))
            )
            np.savez_compressed(path, predictions=oil, train_predictions=train_oil, test_predictions=test_oil)
            hist_path.write_text(json.dumps(result["history"]))
            preds.append(oil)
            train_preds.append(train_oil)
            test_preds.append(test_oil)
            if seed == config["seeds"][0]:
                history = result["history"]
            print(f"{tag} {name} seed {seed} epoch {result['best_epoch']} {time.perf_counter()-started:.1f}s", flush=True)
        out[name] = {
            "predictions": np.vstack(preds),
            "train_predictions": np.vstack(train_preds),
            "test_predictions": np.vstack(test_preds) if test_batch is not None else np.zeros((len(preds), 0)),
            "history": history,
        }
    return out


def _score_table(y, pred, wells, model: str) -> pd.DataFrame:
    rows = per_well_scores(y, pred, wells)
    frame = pd.DataFrame(rows)
    frame.insert(0, "model", model)
    frame.insert(1, "slice", frame["well"])
    macro = {
        "model": model,
        "slice": "macro",
        "well": "macro",
        "n": int(frame["n"].sum()),
        "WAPE": float(frame["WAPE"].mean()),
        "nMAE": float(frame["nMAE"].mean()),
        "R2": float(frame["R2"].mean()),
        "var_y": float(frame["var_y"].mean()),
        "mean_error": float(frame["mean_error"].mean()),
    }
    pooled = {
        "model": model,
        "slice": "pooled",
        "well": "pooled",
        "n": int(len(y)),
        "WAPE": wape(y, pred),
        "nMAE": nmae(y, pred),
        "R2": r2_score(y, pred),
        "var_y": float(np.var(y)),
        "mean_error": float(np.mean(np.asarray(pred) - np.asarray(y))),
    }
    return pd.concat([pd.DataFrame([pooled, macro]), frame.drop(columns=["well"])], ignore_index=True)


def main() -> None:
    git = require_git_state()
    config = load_yaml("configs/stage1b.yaml")
    refuse_forbidden({**config, "primary_arm": config["primary_arm"], "test_scoring": "forbidden", "hpo": "forbidden"})
    if config["primary_arm"] != PRIMARY_ARM:
        raise SystemExit("Stage 1b stays on the predeclared primary arm")
    if list(config["seeds"]) != [0, 1, 2, 3, 4]:
        raise SystemExit("Seeds must stay the pre-declared list 0..4")
    out = ROOT / config["outputs_dir"]
    ckpt = out / "checkpoints" / git["git_commit"]
    fig = out / "figures"
    ckpt.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    panel = load_panel_for_models()
    spec = fit_imaging(panel, PRIMARY_ARM)
    spec_t2 = fit_imaging(panel, "t2_core")
    train = build_tensors(panel, spec, "train", target_mode="oil")
    val = build_tensors(panel, spec, "val", target_mode="oil")
    test = build_tensors(panel, spec, "test", target_mode="oil")
    train_t3 = build_tensors(panel, spec_t2, "train", target_mode="oil")
    val_t3 = build_tensors(panel, spec_t2, "val", target_mode="oil")
    if len(train) != 5370 or len(val) != 628:
        raise SystemExit(f"Unexpected sample counts {len(train)}/{len(val)}")
    # Locked validation is not an input to reference selection or target selection.
    seed = int(config["seeds"][0])
    folds = fold_slices(train.dates, int(config["n_folds"]), float(config["first_cut_fraction"]))
    a1_specs = {
        "A1_linear": ("linear", "day"),
        "A1_ridge": ("ridge", "day"),
        "A1_xgboost": ("xgboost", "day"),
        "A1_window_ridge": ("ridge", "window"),
        "A1_window_xgboost": ("xgboost", "window"),
    }
    day_tr, day_va, day_te = train.tabular, val.tabular, test.tabular
    win_tr, win_va, win_te = window_matrix(train), window_matrix(val), window_matrix(test)
    fold_rows = []
    final_pred = {}
    split_pred = {}
    for name, (kind, view) in a1_specs.items():
        x_tr = day_tr if view == "day" else win_tr
        x_va = day_va if view == "day" else win_va
        x_te = day_te if view == "day" else win_te
        scores = []
        for fold in folds:
            pred = _fit_predict(kind, x_tr[fold["train_mask"]], train.y_oil[fold["train_mask"]], x_tr[fold["pred_mask"]], seed)
            value = macro_wape(train.y_oil[fold["pred_mask"]], pred, train.wells[fold["pred_mask"]])
            scores.append(value)
            fold_rows.append({"model": name, "fold": fold["fold"], "macro_wape": value, **{k: fold[k] for k in ("train_date_max", "pred_date_min", "pred_date_max", "n_train", "n_pred")}})
        split_pred[name] = _fit_predict_splits(
            kind, x_tr, train.y_oil, {"train": x_tr, "validation": x_va, "test": x_te}, seed
        )
        final_pred[name] = split_pred[name]["validation"]
        print(name, "fold-mean WAPE", float(np.mean(scores)), flush=True)
    reference, reference_score = choose_lowest(
        {name: [r["macro_wape"] for r in fold_rows if r["model"] == name] for name in a1_specs},
        config["a1_tie_order"],
    )
    print("A1 reference", reference, reference_score, flush=True)

    target_batches = {"T0": (train, "oil"), "T1": (train, "residual"), "T3": (train_t3, "residual")}
    target_rows = []
    for target, (batch, mode) in target_batches.items():
        target_rows.extend(_fold_network_scores(batch, panel, mode, config, ckpt, target))
    target_frame = pd.DataFrame(target_rows)
    target_scores = {}
    focus_scores = {}
    for target, g in target_frame.groupby("target"):
        family_means = []
        focus_means = []
        for _, fg in g.groupby("model"):
            ordered = fg.sort_values("fold")
            family_means.append(float(ordered["macro_wape"].mean()))
            focus_means.append(float(ordered[ordered["fold"].isin([2, 3])]["macro_wape"].mean()))
        target_scores[target] = family_means
        focus_scores[target] = float(np.mean(focus_means))
    # choose_lowest expects a list per candidate; the list is one score per family, and the mean is the rule.
    chosen_target, chosen_score = choose_lowest(target_scores, config["target_tie_order"])
    print("chosen target", chosen_target, chosen_score, "focus23", focus_scores[chosen_target], flush=True)

    chosen_mode = "oil" if chosen_target == "T0" else "residual"
    chosen_train = train if chosen_target != "T3" else train_t3
    chosen_val = val if chosen_target != "T3" else val_t3
    chosen_spec = spec if chosen_target != "T3" else spec_t2
    if chosen_target == "T3":
        same_dates = np.array_equal(
            pd.to_datetime(chosen_val.dates).strftime("%Y-%m-%d"),
            pd.to_datetime(val.dates).strftime("%Y-%m-%d"),
        )
        same_wells = np.array_equal(np.asarray(chosen_val.wells).astype(str), np.asarray(val.wells).astype(str))
        if not (same_dates and same_wells):
            raise RuntimeError("T3 validation rows are not the t0_core validation rows")
    means = well_means(panel)
    chosen_test = test if chosen_target != "T3" else build_tensors(panel, spec_t2, "test", target_mode="oil")
    seeded = _multiseed(chosen_train, chosen_val, chosen_mode, means, config, ckpt, "val", test_batch=chosen_test)
    upper = prediction_bundle(train, val, panel, seed=seed)
    ref_pred = final_pred[reference]
    y = chosen_val.y_oil
    wells = chosen_val.wells
    mean_pred = {name: block["predictions"].mean(axis=0) for name, block in seeded.items()}
    mean_pred[reference] = ref_pred

    tables = [_score_table(y, ref_pred, wells, reference)]
    for name, pred in mean_pred.items():
        if name == reference:
            continue
        tables.append(_score_table(y, pred, wells, name))
    for name, pred in final_pred.items():
        if name == reference:
            continue
        tables.append(_score_table(y, pred, wells, name))
    metrics = pd.concat(tables, ignore_index=True)
    ref_wape = {
        row["slice"]: row["WAPE"]
        for _, row in metrics[(metrics["model"] == reference)].iterrows()
    }
    metrics["skill_vs_a1_reference"] = [
        skill(row.WAPE, ref_wape[row.slice]) for row in metrics.itertuples(index=False)
    ]
    metrics["skill_display"] = metrics["skill_vs_a1_reference"].map(format_skill)
    metrics["result"] = [
        win_loss(row.WAPE, ref_wape[row.slice]) if row.slice not in {"pooled", "macro"} else ""
        for row in metrics.itertuples(index=False)
    ]
    metrics["pooled_r2_flag"] = np.where(
        metrics["slice"] == "pooled",
        "dominated by high-variance wells; per-well R2 and var_y are the primary reading",
        "",
    )

    # Multi-seed mean and std of per-well WAPE, plus wins of the mean prediction.
    seed_rows = []
    for name, block in seeded.items():
        per_seed = [per_well_scores(y, block["predictions"][i], wells) for i in range(len(config["seeds"]))]
        for well in sorted({r["well"] for r in per_seed[0]}):
            values = [next(r["WAPE"] for r in one if r["well"] == well) for one in per_seed]
            r2s = [next(r["R2"] for r in one if r["well"] == well) for one in per_seed]
            seed_rows.append(
                {
                    "model": name,
                    "well": well,
                    "WAPE_mean": float(np.mean(values)),
                    "WAPE_std": float(np.std(values, ddof=1)),
                    "R2_mean": float(np.mean(r2s)),
                    "R2_std": float(np.std(r2s, ddof=1)),
                    "var_y": next(r["var_y"] for r in per_seed[0] if r["well"] == well),
                    "n": next(r["n"] for r in per_seed[0] if r["well"] == well),
                }
            )
        macros = [macro_wape(y, block["predictions"][i], wells) for i in range(len(config["seeds"]))]
        pools = [r2_score(y, block["predictions"][i]) for i in range(len(config["seeds"]))]
        seed_rows.append(
            {
                "model": name,
                "well": "macro_wape_and_pooled_r2",
                "WAPE_mean": float(np.mean(macros)),
                "WAPE_std": float(np.std(macros, ddof=1)),
                "R2_mean": float(np.mean(pools)),
                "R2_std": float(np.std(pools, ddof=1)),
                "var_y": float(np.var(y)),
                "n": int(len(y)),
            }
        )
    seed_table = pd.DataFrame(seed_rows)
    family_macro = (
        seed_table[seed_table["well"] == "macro_wape_and_pooled_r2"].set_index("model")["WAPE_mean"].to_dict()
    )
    best_family = min(family_macro, key=family_macro.get)
    ref_by_well = metrics[(metrics["model"] == reference) & ~metrics["slice"].isin(["pooled", "macro"])].set_index("slice")["WAPE"]
    family_wells = seed_table[(seed_table["model"] == best_family) & (seed_table["well"] != "macro_wape_and_pooled_r2")]
    wells_won = int(sum(float(row.WAPE_mean) < float(ref_by_well[row.well]) for row in family_wells.itertuples(index=False)))
    ci = block_bootstrap_mean_ci(
        paired_abs_diff(y, mean_pred[best_family], ref_pred),
        wells,
        chosen_val.dates,
        block_length=int(config["block_length"]),
        n_resamples=int(config["bootstrap_resamples"]),
        seed=int(config["bootstrap_seed"]),
    )
    gate = evaluate_gate(family_macro[best_family], ref_wape["macro"], wells_won, ci["ci_low"], ci["ci_high"])

    histories = {name: block["history"] for name, block in seeded.items() if block["history"]}
    save_learning_curves(histories, fig / "learning_curves_seed0.png")
    (fig / "learning_curves_seed0.json").write_text(json.dumps(histories))
    series = {reference: ref_pred, **mean_pred}
    save_prediction_series(chosen_val.dates, wells, y, series, fig / "pred_vs_actual_validation.png")
    bias = []
    for name, pred in series.items():
        for row in debiased_r2(y, pred, wells):
            bias.append({"model": name, **row})
    bias_table = pd.DataFrame(bias)
    extra = extrapolation_table(chosen_train, chosen_val, chosen_spec)
    cnn_wape = {
        row["slice"]: row["WAPE"]
        for _, row in metrics[(metrics["model"] == "cnn") & ~metrics["slice"].isin(["pooled", "macro"])].iterrows()
    }
    save_extrapolation_figure(extra, cnn_wape, fig / "extrapolation_vs_cnn_wape.png")
    threshold = float(config["extrapolation_fraction_threshold"])
    day_extra = extra[extra["scope"] == "prediction_day"]
    conclusions = []
    for model_name in ("cnn", "mlp_matched_to_cnn"):
        sub = metrics[(metrics["model"] == model_name) & ~metrics["slice"].isin(["pooled", "macro"])]
        worst = sub.sort_values("WAPE", ascending=False).iloc[0]
        frac = float(day_extra.loc[day_extra["well"] == worst["slice"], "fraction_outside"].iloc[0])
        if frac > threshold:
            conclusions.append(
                f"{model_name} on {worst['slice']}: {frac:.3f} of prediction-day inputs are outside the train min/max, above the pre-declared {threshold:.2f} threshold, so extrapolation is a plausible contributor."
            )
        else:
            conclusions.append(
                f"{model_name} on {worst['slice']}: {frac:.3f} of prediction-day inputs are outside the train min/max, below the pre-declared {threshold:.2f} threshold, so this error is not attributed to extrapolation."
            )

    # Scenario 1: F-14 only. Scaler and arrangement are refit on that well. Same chosen target.
    well_name = str(config["single_well"])
    panel_one = panel.loc[panel["WELL_BORE_CODE"] == well_name].copy()
    spec_one = fit_imaging(panel_one, "t2_core" if chosen_target == "T3" else PRIMARY_ARM)
    train_one = build_tensors(panel_one, spec_one, "train", target_mode="oil")
    val_one = build_tensors(panel_one, spec_one, "val", target_mode="oil")
    if len(val_one) != int(config["single_well_validation_rows"]):
        raise SystemExit(f"F-14 validation rows are {len(val_one)}, expected {config['single_well_validation_rows']}")
    primary_dates = set(pd.to_datetime(val.dates[np.asarray(val.wells).astype(str) == well_name]).strftime("%Y-%m-%d"))
    scenario_dates = set(pd.to_datetime(val_one.dates).strftime("%Y-%m-%d"))
    if primary_dates != scenario_dates:
        raise SystemExit("F-14 scenario validation dates differ from the pooled validation dates")
    one_folds = fold_slices(train_one.dates, int(config["n_folds"]), float(config["first_cut_fraction"]))
    one_scores = {name: [] for name in a1_specs}
    one_x = {
        "day": (train_one.tabular, val_one.tabular),
        "window": (window_matrix(train_one), window_matrix(val_one)),
    }
    one_final = {}
    for name, (kind, view) in a1_specs.items():
        x_tr, x_va = one_x[view]
        for fold in one_folds:
            pred = _fit_predict(kind, x_tr[fold["train_mask"]], train_one.y_oil[fold["train_mask"]], x_tr[fold["pred_mask"]], seed)
            one_scores[name].append(macro_wape(train_one.y_oil[fold["pred_mask"]], pred, train_one.wells[fold["pred_mask"]]))
        one_final[name] = _fit_predict(kind, x_tr, train_one.y_oil, x_va, seed)
    one_reference, _ = choose_lowest(one_scores, config["a1_tie_order"])
    one_means = well_means(panel_one)
    one_seeded = _multiseed(train_one, val_one, chosen_mode, one_means, config, ckpt, "f14")
    one_mean = {name: block["predictions"].mean(axis=0) for name, block in one_seeded.items()}
    one_tables = [_score_table(val_one.y_oil, one_final[one_reference], val_one.wells, one_reference)]
    for name, pred in {**one_final, **one_mean}.items():
        if name == one_reference:
            continue
        one_tables.append(_score_table(val_one.y_oil, pred, val_one.wells, name))
    one_metrics = pd.concat(one_tables, ignore_index=True)

    # Calendar-gap ablation. Evaluation stays on the original 628 validation rows.
    samples = gap_train_samples(panel)
    if len(samples) != 425:
        raise SystemExit(f"Expected 425 calendar-gap train samples, found {len(samples)}")
    missing = missing_date_rows(samples)
    raw = load_daily_production("data/raw/Volve production data.xlsx")
    raw = raw.loc[raw["WELL_BORE_CODE"].isin(panel["WELL_BORE_CODE"].unique())].copy()
    raw["DATEPRD"] = pd.to_datetime(raw["DATEPRD"]).dt.normalize()
    raw_dates = set(zip(raw["WELL_BORE_CODE"].astype(str), raw["DATEPRD"]))
    sensor_nan = raw.loc[raw[A1_BASE_SENSORS].isna().any(axis=1), ["WELL_BORE_CODE", "DATEPRD"]]
    nan_keys = set(zip(sensor_nan["WELL_BORE_CODE"].astype(str), sensor_nan["DATEPRD"]))
    cleaning = pd.read_csv(ROOT / "outputs" / "PROVENANCE.csv")
    cleaning["DATEPRD"] = pd.to_datetime(cleaning["DATEPRD"]).dt.normalize()
    drop_rules = {"exclude_injector", "exclude_F1C_WI_zero", "trim_pre_or_end_of_life"}
    rules = {}
    for record in cleaning.itertuples(index=False):
        if record.rule not in drop_rules:
            continue
        key = (str(record.WELL_BORE_CODE), pd.Timestamp(record.DATEPRD))
        rules[key] = rules.get(key, record.rule)
    missing["cause"] = [
        classify_missing_date(r.WELL_BORE_CODE, r.missing_date, raw_dates, rules, nan_keys)
        for r in missing.itertuples(index=False)
    ]
    by_well_year = samples.groupby(["WELL_BORE_CODE", "year"]).size().reset_index(name="n_samples")
    cause_counts = missing.groupby("cause").size().reset_index(name="n_missing_dates")

    recovered_x = []
    recovered_y = []
    frames = {w: g.copy() for w, g in panel.groupby("WELL_BORE_CODE", sort=False)}
    oil_map = {
        (str(r.WELL_BORE_CODE), pd.Timestamp(r.DATEPRD).strftime("%Y-%m-%d")): float(r.BORE_OIL_VOL)
        for r in panel.itertuples(index=False)
    }
    for record in samples.itertuples(index=False):
        sensors, shut, partial, miss = causal_imputed_window(
            frames[record.WELL_BORE_CODE], record.DATEPRD, spec.train_medians
        )
        order = [A1_BASE_SENSORS.index(col) for col in spec.arrangement]
        scaled = scale_arrangement(sensors[:, order], spec)
        packed = np.concatenate([scaled, shut[:, None], partial[:, None], miss[:, None]], axis=1)
        recovered_x.append(packed.reshape(-1))
        recovered_y.append(oil_map[(record.WELL_BORE_CODE, record.DATEPRD)])
    base_x = _masked_design(train)
    base_va = _masked_design(val)
    gap_model = _fit_predict(
        "xgboost",
        np.vstack([base_x, np.vstack(recovered_x)]),
        np.concatenate([train.y_oil, np.asarray(recovered_y)]),
        base_va,
        seed,
    )
    plain = final_pred["A1_window_xgboost"]
    gap_table = pd.concat(
        [
            _score_table(val.y_oil, plain, val.wells, "A1_window_xgboost"),
            _score_table(val.y_oil, gap_model, val.wells, "A1_window_xgboost_plus_imputed_gaps"),
        ],
        ignore_index=True,
    )

    hold_fit, hold_out, hold_info = chronological_masks(train.dates, float(config["holdout_fraction"]))
    meta = {
        "git_commit": git["git_commit"],
        "clean_tree": git["clean_tree"],
        "primary_arm": PRIMARY_ARM,
        "chosen_target": chosen_target,
        "chosen_target_score": chosen_score,
        "fold23_mean_of_family_means": focus_scores,
        "a1_reference": reference,
        "a1_reference_fold_mean_macro_wape": reference_score,
        "best_network_family": best_family,
        "gate": gate,
        "paired_bootstrap": ci,
        "protocol": {
            "optimizer": "adam",
            "learning_rate": config["learning_rate"],
            "weight_decay": config["weight_decay"],
            "loss": "mse",
            "target_scaling": "none",
            "output_layer": "linear unit",
            "max_epochs": config["max_epochs"],
            "patience": config["patience"],
            "early_stopping": config["early_stopping"],
            "holdout": hold_info,
            "n_fit_samples_before_holdout": int(hold_fit.sum()),
            "n_holdout_samples": int(hold_out.sum()),
            "refit": "all fitting dates for the selected epoch count; locked validation is not used",
        },
        "test_scored": False,
        "error_metrics": (
            "MAE, MSE, RMSE, and R2 are written for train, validation, and test in error_metrics.csv. "
            "Test was not used to choose the reference, the target, or the epoch."
        ),
        "hpo": False,
        "extrapolation_conclusions": conclusions,
    }
    save_json(meta, out / "run_meta.json")
    metrics.to_csv(out / "val_metrics.csv", index=False)
    seed_table.to_csv(out / "multiseed_wape.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "a1_reference_folds.csv", index=False)
    target_frame.to_csv(out / "target_folds.csv", index=False)
    bias_table.to_csv(out / "bias_diagnostic.csv", index=False)
    extra.to_csv(out / "extrapolation.csv", index=False)
    one_metrics.to_csv(out / "scenario1_f14.csv", index=False)
    samples.to_csv(out / "calendar_gap_samples.csv", index=False)
    missing.to_csv(out / "calendar_gap_missing_dates.csv", index=False)
    by_well_year.to_csv(out / "calendar_gap_by_well_year.csv", index=False)
    cause_counts.to_csv(out / "calendar_gap_causes.csv", index=False)
    gap_table.to_csv(out / "calendar_gap_ablation.csv", index=False)
    upper_table = pd.concat(
        [_score_table(val.y_oil, upper[name], val.wells, name) for name in ("persistence", "A2_linear", "A2_ridge", "A2_xgboost")],
        ignore_index=True,
    )
    upper_table.to_csv(out / "upper_reference_oil_lags.csv", index=False)
    error_rows = []
    for name, preds in split_pred.items():
        for split_name, actual in (("train", train.y_oil), ("validation", val.y_oil), ("test", test.y_oil)):
            error_rows.append(split_error_row("stage1b", "t0_core", name, split_name, actual, preds[split_name]))
    for name, block in seeded.items():
        for split_name, actual, key in (
            ("train", chosen_train.y_oil, "train_predictions"),
            ("validation", chosen_val.y_oil, "predictions"),
            ("test", chosen_test.y_oil, "test_predictions"),
        ):
            error_rows.append(
                split_error_row("stage1b", chosen_target, name, split_name, actual, block[key].mean(axis=0))
            )
    error_table = pd.DataFrame(error_rows)
    error_table.to_csv(out / "error_metrics.csv", index=False)

    def skill_view(frame: pd.DataFrame) -> pd.DataFrame:
        view = frame.copy()
        if "skill_vs_a1_reference" in view.columns:
            view["skill_vs_a1_reference"] = view["skill_display"]
        return view

    lines = [
        "# Stage 1b",
        "",
        f"git_commit: {git['git_commit']}",
        f"clean_tree: {git['clean_tree']}",
        "",
        "Smoke-test Stage 1 is not a claim. Early stopping here uses the last 10% of fitting dates. "
        f"Holdout dates {hold_info['hold_date_min']} through {hold_info['hold_date_max']}. "
        "The scored network is refit on all fitting dates for that epoch count. "
        "Optimizer Adam, MSE, unscaled target, linear output unit. Locked validation does not select the epoch.",
        "",
        f"A1 reference, chosen on train folds only: **{reference}** (fold-mean macro WAPE {reference_score:.4f}).",
        f"Primary target, chosen on train folds only: **{chosen_target}** (score {chosen_score:.4f}). "
        "Folds 2–3 are reported and were not the selector.",
        "",
        "## A1 fold macro WAPE",
        "",
        _md(pd.DataFrame(fold_rows), ["model", "fold", "macro_wape", "n_pred", "train_date_max", "pred_date_min", "pred_date_max"]),
        "",
        "## Target fold macro WAPE",
        "",
        _md(target_frame, ["target", "model", "fold", "macro_wape", "n_pred", "best_epoch"]),
        "",
        "## Validation, mean over seeds for networks",
        "",
        "Pooled R² is flagged: it is dominated by high-variance wells. Per-well WAPE, nMAE, R², and var(y) are the primary numbers. "
        "Skill below -10 is printed as `<-10`.",
        "",
        _md(
            skill_view(metrics),
            ["model", "slice", "n", "WAPE", "nMAE", "R2", "var_y", "skill_vs_a1_reference", "result", "pooled_r2_flag"],
        ),
        "",
        "## Multi-seed mean ± std",
        "",
        _md(seed_table, ["model", "well", "n", "WAPE_mean", "WAPE_std", "R2_mean", "R2_std", "var_y"]),
        "",
        "## Upper reference: uses oil lags",
        "",
        "These rows are not competitors and are not used in the skill column.",
        "",
        _md(upper_table, ["model", "slice", "n", "WAPE", "nMAE", "R2", "var_y"]),
        "",
        "## Bias diagnostic (not a model)",
        "",
        _md(bias_table, ["model", "well", "n", "bias", "R2", "R2_after_removing_bias", "var_y"]),
        "",
        "## Extrapolation",
        "",
        *conclusions,
        "",
        "## Paired bootstrap and gate",
        "",
        f"Best network family by mean macro WAPE: {best_family}. Wells won: {wells_won}.",
        f"Mean paired absolute-error difference {ci['point']:.4f}, 95% CI [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}].",
        f"Proceed to PSO: {gate['proceed_to_pso']}.",
        "",
        "## Scenario 1, F-14 only, 149 validation rows",
        "",
        f"Single-well A1 reference from F-14 train folds: {one_reference}.",
        "",
        _md(one_metrics, ["model", "slice", "n", "WAPE", "nMAE", "R2", "var_y"]),
        "",
        "## Calendar-gap loss",
        "",
        "425 train samples. Counts by well and year, then causes of the missing dates inside those windows.",
        "",
        _md(by_well_year, ["WELL_BORE_CODE", "year", "n_samples"]),
        "",
        _md(cause_counts, ["cause", "n_missing_dates"]),
        "",
        _md(gap_table[gap_table["slice"].isin(["pooled", "macro"]) | True], ["model", "slice", "n", "WAPE", "nMAE", "R2", "var_y"]),
        "",
        "## MAE, MSE, RMSE, and R²",
        "",
        "Train, validation, and test. The model was chosen without the test split. "
        "Train numbers are in-sample because the reported network is refit on all training dates.",
        "",
        _md(error_table, ["information_set", "model", "split", "n", "MAE", "MSE", "RMSE", "R2"]),
        "",
        "Figures: `figures/learning_curves_seed0.png`, `figures/pred_vs_actual_validation.png`, `figures/extrapolation_vs_cnn_wape.png`.",
        "",
    ]
    text = "\n".join(lines)
    (out / "STAGE1B.md").write_text(text)
    print(text)
    print("gate", gate, flush=True)


if __name__ == "__main__":
    main()
