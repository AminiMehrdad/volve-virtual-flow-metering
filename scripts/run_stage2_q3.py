#!/usr/bin/env python3
"""Q3 exploratory checks. Nothing here is chosen from validation. No test."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.gap_impute import causal_imputed_window
from src.data.stage2_sets import _fill_sensors, align_map, previous_operating_map
from src.data.model_images import (
    DROP_GAP,
    SEQ_LEN,
    build_tensors,
    fit_imaging,
    iter_sample_decisions,
    load_panel_for_models,
)
from src.features.physical_a1 import A1_BASE_SENSORS
from src.train.metric_policy import macro_wape, per_well_scores
from src.train.stage1b import (
    NETWORKS,
    fold_slices,
    run_protocol,
    scale_arrangement,
    subset_tensors,
    to_oil,
    training_target,
    well_means,
    window_matrix,
)
from src.train.stage2_fit import RIDGE_ALPHAS, XGB_GRID, _xgb
from src.utils.io import require_git_state, save_json
from sklearn.linear_model import Ridge

PLAN_COMMIT = "b9c98e6da77e8bba54c746c410f9b4c2da537e23"
CFG = {
    "device": "cuda",
    "max_epochs": 40,
    "patience": 8,
    "batch_size": 64,
    "learning_rate": 0.000938,
    "weight_decay": 0.0,
    "holdout_fraction": 0.10,
}
SEEDS = (0, 1, 2, 3, 4)
SELECT_TIE = ("T0", "T1", "T3")


def _plan_ok() -> None:
    from src.utils.io import assert_stage2_plan

    assert_stage2_plan()


def _fold_macro(y, pred, wells) -> float:
    return macro_wape(y, pred, wells)


def run_targets(panel, root: Path) -> None:
    spec0 = fit_imaging(panel, "t0_core")
    spec2 = fit_imaging(panel, "t2_core")
    batches = {
        "T0": build_tensors(panel, spec0, "train", target_mode="oil"),
        "T1": build_tensors(panel, spec0, "train", target_mode="oil"),
        "T3": build_tensors(panel, spec2, "train", target_mode="oil"),
    }
    val = {
        "T0": build_tensors(panel, spec0, "val", target_mode="oil"),
        "T1": build_tensors(panel, spec0, "val", target_mode="oil"),
        "T3": build_tensors(panel, spec2, "val", target_mode="oil"),
    }
    if not np.array_equal(batches["T0"].dates, batches["T3"].dates):
        raise RuntimeError("T0 and T3 training dates differ")
    rows = []
    folds = fold_slices(batches["T0"].dates)
    for mode in SELECT_TIE:
        batch = batches[mode]
        for name in NETWORKS:
            scores = []
            for fold in folds:
                means = well_means(panel, fold["train_date_max"])
                keep = np.array([str(w) in means for w in batch.wells])
                fit = subset_tensors(batch, fold["train_mask"] & keep)
                pred_rows = subset_tensors(batch, fold["pred_mask"] & keep)
                y_fit = training_target(fit.y_oil, fit.wells, "residual" if mode != "T0" else "oil", means)
                result = run_protocol(name, fit, y_fit, pred_rows, CFG, 0)
                pred = to_oil(result["predictions"], pred_rows.wells, "residual" if mode != "T0" else "oil", means)
                scores.append(_fold_macro(pred_rows.y_oil, pred, pred_rows.wells))
            rows.append({"target": mode, "model": name, "fold_mean_macro_wape": float(np.mean(scores)), "fold_wapes": " ".join(f"{s:.6f}" for s in scores), "selects": name == "cnn2d_lstm"})
            print(f"Q3a {mode} {name} {rows[-1]['fold_mean_macro_wape']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    selector = table.loc[table["model"] == "cnn2d_lstm"].set_index("target")["fold_mean_macro_wape"]
    winner = sorted(SELECT_TIE, key=lambda name: (selector[name], SELECT_TIE.index(name)))[0]
    scored = val[winner]
    means = well_means(panel, None)
    y_fit = training_target(batches[winner].y_oil, batches[winner].wells, "residual" if winner != "T0" else "oil", means)
    result = run_protocol("cnn2d_lstm", batches[winner], y_fit, scored, CFG, 0)
    pred = to_oil(result["predictions"], scored.wells, "residual" if winner != "T0" else "oil", means)
    report = per_well_scores(scored.y_oil, pred, scored.wells)
    pd.DataFrame(report).to_csv(root / "q3a_validation_once.csv", index=False)
    table.to_csv(root / "q3a_folds.csv", index=False)
    (root / "q3a.md").write_text(
        "\n".join(
            [
                "# Q3a exploratory",
                "",
                "Stage 1b chose T0 by the unweighted mean of five networks. That average does not vote here.",
                "The selector is CNN2D-LSTM fold-mean macro WAPE only. Ties go to T0, then T1, then T3.",
                f"Selected target: {winner}. The validation table is not allowed to change that choice.",
                "",
                table.to_csv(index=False),
                "",
            ]
        )
    )


def run_arms(panel, root: Path, ckpt: Path) -> None:
    rows = []
    for arm in ("t0_eng", "t2_core", "t2_eng"):
        spec = fit_imaging(panel, arm)
        train = build_tensors(panel, spec, "train")
        val = build_tensors(panel, spec, "val")
        x_train, x_val = window_matrix(train), window_matrix(val)
        for alpha, model in ((1.0, Ridge(alpha=1.0)),):
            model.fit(x_train, train.y_oil)
            pred = model.predict(x_val)
            rows.append(_score_row(arm, "ridge_alpha_1", val, pred, None))
        tree = _xgb({"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1}, 0)
        tree.fit(x_train, train.y_oil)
        rows.append(_score_row(arm, "xgboost_stage1b_defaults", val, tree.predict(x_val), None))
        for name in NETWORKS:
            preds = []
            for seed in SEEDS:
                path = ckpt / f"{arm}_{name}_seed{seed}.npy"
                if path.exists():
                    preds.append(np.load(path))
                else:
                    print(f"Q3b {arm} {name} seed {seed}", flush=True)
                    result = run_protocol(name, train, train.y_oil, val, CFG, seed)
                    np.save(path, result["predictions"])
                    preds.append(result["predictions"])
            rows.append(_score_row(arm, name, val, np.mean(preds, axis=0), preds))
    table = pd.DataFrame(rows)
    table.to_csv(root / "q3b_arms.csv", index=False)
    (root / "q3b.md").write_text(
        "# Q3b exploratory\n\nAll three arms are reported. None is selected.\n\n" + table.to_csv(index=False)
    )


def _score_row(arm, model, val, pred, seed_preds):
    wells = per_well_scores(val.y_oil, pred, val.wells)
    wapes = [row["WAPE"] for row in wells]
    macros = [macro_wape(val.y_oil, one, val.wells) for one in seed_preds] if seed_preds else [macro_wape(val.y_oil, pred, val.wells)]
    return {
        "label": "exploratory",
        "arm": arm,
        "model": model,
        "macro_wape": float(np.mean(macros)),
        "macro_wape_std": float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
        "median_wape": float(np.median(wapes)),
        "chosen": False,
    }


def _imputed_matrix(panel, spec, batch):
    base = window_matrix(batch)
    missing = np.zeros((len(batch), SEQ_LEN), dtype=float)
    original = np.concatenate([base, missing], axis=1)
    frames = {well: group.copy() for well, group in panel.groupby("WELL_BORE_CODE", sort=False)}
    order = [A1_BASE_SENSORS.index(col) for col in spec.arrangement]
    extra_x, extra_y, extra_dates, extra_wells = [], [], [], []
    for decision in iter_sample_decisions(panel, SEQ_LEN):
        if decision["reason"] != DROP_GAP or decision["split"] != "train":
            continue
        sensors, shut, partial, miss = causal_imputed_window(
            frames[decision["well"]], decision["date"], spec.train_medians, SEQ_LEN, A1_BASE_SENSORS
        )
        ordered = sensors[:, order]
        scaled = scale_arrangement(ordered[None, :, :], spec)[0]
        core = np.concatenate([scaled, np.stack([shut, partial], axis=1)], axis=1).reshape(-1)
        extra_x.append(np.concatenate([core, miss]))
        extra_y.append(float(decision["pred"]["BORE_OIL_VOL"]))
        extra_dates.append(np.datetime64(pd.Timestamp(decision["date"])))
        extra_wells.append(decision["well"])
    if extra_x:
        return original, np.vstack(extra_x), np.asarray(extra_y), np.asarray(extra_dates), np.asarray(extra_wells)
    return original, np.zeros((0, original.shape[1])), np.zeros((0,)), np.array([], dtype="datetime64[ns]"), np.array([])


def run_carry(panel, root: Path) -> None:
    spec = fit_imaging(panel, "t0_core")
    train = build_tensors(panel, spec, "train")
    val = build_tensors(panel, spec, "val")
    base_x = window_matrix(train)
    adopted_x, extra_x, extra_y, extra_dates, _ = _imputed_matrix(_fill_sensors(panel), spec, train)
    folds = fold_slices(train.dates)
    rows = []
    params = {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1}
    for fold in folds:
        plain = _xgb(params, 0)
        plain.fit(base_x[fold["train_mask"]], train.y_oil[fold["train_mask"]])
        plain_pred = plain.predict(base_x[fold["pred_mask"]])
        extra_keep = extra_dates <= np.datetime64(pd.Timestamp(fold["train_date_max"]))
        fit_x = np.vstack([adopted_x[fold["train_mask"]], extra_x[extra_keep]]) if extra_keep.any() else adopted_x[fold["train_mask"]]
        fit_y = np.concatenate([train.y_oil[fold["train_mask"]], extra_y[extra_keep]]) if extra_keep.any() else train.y_oil[fold["train_mask"]]
        filled = _xgb(params, 0)
        filled.fit(fit_x, fit_y)
        filled_pred = filled.predict(adopted_x[fold["pred_mask"]])
        rows.append(
            {
                "fold": fold["fold"],
                "plain_macro_wape": macro_wape(train.y_oil[fold["pred_mask"]], plain_pred, train.wells[fold["pred_mask"]]),
                "carry_macro_wape": macro_wape(train.y_oil[fold["pred_mask"]], filled_pred, train.wells[fold["pred_mask"]]),
                "n_extra_train": int(extra_keep.sum()),
            }
        )
    table = pd.DataFrame(rows)
    plain_mean = float(table["plain_macro_wape"].mean())
    carry_mean = float(table["carry_macro_wape"].mean())
    adopted = carry_mean < plain_mean
    lines = [
        "# Q3c exploratory",
        "",
        "The 803 missing dates inside Stage 1b's gap windows are absent from the raw sheet. "
        "Inputs for those days are constructed by copying the latest earlier row and setting a missing-day mask. "
        "Targets are never imputed. A constructed row is not a prediction day.",
        f"Fold-mean macro WAPE plain {plain_mean:.6f}, carry-forward {carry_mean:.6f}. Adopted: {adopted}.",
        "Adoption requires a strictly lower fold-mean macro WAPE. The scored rows are the original fold rows.",
        "",
        table.to_csv(index=False),
        "",
    ]
    if adopted:
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(extra_x).tobytes())
        digest.update(np.ascontiguousarray(extra_dates, dtype="datetime64[ns]").tobytes())
        panel_hash = digest.hexdigest()
        val_x = np.concatenate([window_matrix(val), np.zeros((len(val), SEQ_LEN))], axis=1)
        all_x = np.vstack([adopted_x, extra_x]) if len(extra_x) else adopted_x
        all_y = np.concatenate([train.y_oil, extra_y]) if len(extra_y) else train.y_oil
        choice = _choose_with_extras(adopted_x, train, extra_x, extra_y, extra_dates)
        ridge = Ridge(alpha=choice["alpha"])
        ridge.fit(all_x, all_y)
        tree = _xgb(choice["xgb"], 0)
        tree.fit(all_x, all_y)
        persist = train  # placeholder to keep the name local
        del persist
        persist_map = previous_operating_map(panel, "BORE_OIL_VOL")
        persist_pred = align_map(persist_map, val.wells, val.dates, float(np.nanmedian(train.y_oil)))
        ref_rows = []
        for label, pred in (
            ("ridge", ridge.predict(val_x)),
            ("xgboost", tree.predict(val_x)),
            ("persistence", persist_pred),
        ):
            ref_rows.append(
                {
                    "label": "exploratory",
                    "model": label,
                    "macro_wape": macro_wape(val.y_oil, pred, val.wells),
                    "median_wape": float(np.median([r["WAPE"] for r in per_well_scores(val.y_oil, pred, val.wells)])),
                    "panel_hash": panel_hash,
                }
            )
        pd.DataFrame(ref_rows).to_csv(root / "q3c_references_once.csv", index=False)
        lines.append(f"Rebuilt-panel hash `{panel_hash}`. References were refit once. This does not replace Q1.")
        lines.append("")
        lines.append(pd.DataFrame(ref_rows).to_csv(index=False))
    table.to_csv(root / "q3c_folds.csv", index=False)
    (root / "q3c.md").write_text("\n".join(lines))


def _fit_fold(x, train, extra_x, extra_y, extra_dates, fold, model):
    extra_keep = extra_dates <= np.datetime64(pd.Timestamp(fold["train_date_max"]))
    fit_x = np.vstack([x[fold["train_mask"]], extra_x[extra_keep]]) if np.any(extra_keep) else x[fold["train_mask"]]
    fit_y = np.concatenate([train.y_oil[fold["train_mask"]], extra_y[extra_keep]]) if np.any(extra_keep) else train.y_oil[fold["train_mask"]]
    model.fit(fit_x, fit_y)
    pred = model.predict(x[fold["pred_mask"]])
    return macro_wape(train.y_oil[fold["pred_mask"]], pred, train.wells[fold["pred_mask"]])


def _choose_with_extras(x, train, extra_x, extra_y, extra_dates):
    """Q1 grid, original fold dates, constructed rows used only as earlier inputs."""
    folds = fold_slices(train.dates)
    best_alpha, best_score = None, None
    for alpha in RIDGE_ALPHAS:
        scores = [_fit_fold(x, train, extra_x, extra_y, extra_dates, fold, Ridge(alpha=float(alpha))) for fold in folds]
        mean = float(np.mean(scores))
        if best_score is None or mean < best_score or (mean == best_score and alpha < best_alpha):
            best_alpha, best_score = alpha, mean
    best_cell, best_tree = None, None
    for cell in XGB_GRID:
        scores = [_fit_fold(x, train, extra_x, extra_y, extra_dates, fold, _xgb(cell, 0)) for fold in folds]
        mean = float(np.mean(scores))
        key = (mean, cell["n_estimators"], cell["max_depth"], cell["learning_rate"])
        if best_tree is None or key < best_cell:
            best_cell, best_tree = key, cell
    return {"alpha": best_alpha, "xgb": best_tree}


def run_f12(panel, root: Path, ckpt: Path) -> None:
    well = "NO 15/9-F-12 H"
    spec = fit_imaging(panel.loc[panel["WELL_BORE_CODE"] == well].copy(), "t0_core")
    train = build_tensors(panel.loc[panel["WELL_BORE_CODE"] == well].copy(), spec, "train")
    val = build_tensors(panel.loc[panel["WELL_BORE_CODE"] == well].copy(), spec, "val")
    rows = []
    for name in NETWORKS:
        preds = []
        for seed in SEEDS:
            path = ckpt / f"f12_{name}_seed{seed}.npy"
            if path.exists():
                preds.append(np.load(path))
            else:
                print(f"Q3d {name} seed {seed}", flush=True)
                result = run_protocol(name, train, train.y_oil, val, CFG, seed)
                np.save(path, result["predictions"])
                preds.append(result["predictions"])
        mean = np.mean(preds, axis=0)
        alone = macro_wape(val.y_oil, mean, val.wells)
        rows.append({"label": "exploratory", "model": name, "training": "F-12 alone", "macro_wape": alone, "n_val": len(val)})
    pooled = pd.read_csv("outputs/stage1b/multiseed_wape.csv")
    pooled = pooled.loc[pooled["well"] == well, ["model", "WAPE_mean", "WAPE_std"]]
    pooled["label"] = "exploratory"
    pooled["training"] = "pooled Stage 1b"
    rows_df = pd.DataFrame(rows)
    rows_df.to_csv(root / "q3d_f12.csv", index=False)
    pooled.to_csv(root / "q3d_pooled_stage1b.csv", index=False)
    (root / "q3d.md").write_text(
        "\n".join(
            [
                "# Q3d exploratory",
                "",
                "F-12 trained alone, same validation dates, scaler refit on that well. "
                "The pooled column is the Stage 1b five-seed WAPE, not a new fit.",
                f"Validation rows: {len(val)}.",
                "",
                rows_df.to_csv(index=False),
                "",
                pooled.to_csv(index=False),
                "",
            ]
        )
    )


def main() -> None:
    _plan_ok()
    git = require_git_state()
    root = Path("outputs/stage2/q3")
    ckpt = root / "checkpoints" / git["git_commit"]
    ckpt.mkdir(parents=True, exist_ok=True)
    panel = load_panel_for_models()
    if not (root / "q3a_folds.csv").exists():
        run_targets(panel, root)
    if not (root / "q3b_arms.csv").exists():
        run_arms(panel, root, ckpt)
    if not (root / "q3c_folds.csv").exists():
        run_carry(panel, root)
    if not (root / "q3d_f12.csv").exists():
        run_f12(panel, root, ckpt)
    save_json(
        {"git_commit": git["git_commit"], "clean_tree": git["clean_tree"], "plan_commit": PLAN_COMMIT, "test_scored": False, "label": "exploratory"},
        root / "run_meta.json",
    )
    print("Q3 done", flush=True)


if __name__ == "__main__":
    main()
