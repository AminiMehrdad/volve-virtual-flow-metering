#!/usr/bin/env python3
"""Q1: fixed hyperparameters, four information sets, validation only."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data.model_images import load_panel_for_models
from src.data.stage2_sets import (
    align_map,
    design_matrix,
    moving_average_map,
    oil_gas_ratio_map,
    prepare_evaluation,
    previous_operating_map,
)
from src.train.metric_policy import format_skill, macro_wape, per_well_scores, skill, split_error_row
from src.train.stage1b import fold_slices
from src.train.stage2_fit import (
    Q1_NETWORKS,
    choose_reference,
    choose_tree_grid,
    refit_reference,
    run_q1_network,
    summarize_prediction,
)
from src.utils.io import require_git_state, save_json

PLAN_COMMIT = "b9c98e6da77e8bba54c746c410f9b4c2da537e23"
SETS = ("A0", "A2", "P", "B")
CONFIG = {
    "device": "cuda",
    "max_epochs": 40,
    "patience": 8,
    "batch_size": 64,
    "learning_rate": 0.000938,
    "weight_decay": 0.0,
    "holdout_fraction": 0.10,
    "seeds": [0, 1, 2, 3, 4],
}


def _plan_commit() -> str:
    from src.utils.io import assert_stage2_plan

    return assert_stage2_plan()


def _finite(values: np.ndarray, fallback: float) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    out[~np.isfinite(out)] = float(fallback)
    return out


def _aligned(mapping, batch, fallback) -> np.ndarray:
    return _finite(align_map(mapping, batch.wells, batch.dates), fallback)


def _fixed_predictions(panel, train, val, test):
    column = "rate_per_hour" if train.name == "B" else "BORE_OIL_VOL"
    persist_map = previous_operating_map(panel, column)
    fallback = float(np.nanmedian(train.y))
    batches = (train, val, test)
    pred = {"persistence": tuple(_aligned(persist_map, batch, fallback) for batch in batches)}
    if train.name == "A0":
        ratio_map = oil_gas_ratio_map(panel)
        pred["oil_gas_ratio"] = tuple(_aligned(ratio_map, batch, fallback) for batch in batches)
    if train.name == "B":
        average_map = moving_average_map(panel, "rate_per_hour", 7)
        pred["ma7"] = tuple(_aligned(average_map, batch, fallback) for batch in batches)
    return pred


def _reference_splits(name, train, val, test, choice, fixed):
    if name in fixed:
        train_pred, val_pred, test_pred = fixed[name]
        return {"train": train_pred, "validation": val_pred, "test": test_pred}
    from sklearn.linear_model import Ridge

    from src.train.stage2_fit import _xgb

    trees = choice["trees"]
    model = Ridge(alpha=float(trees["ridge"]["alpha"])) if name == "ridge" else _xgb(trees["xgboost"]["params"], 0)
    model.fit(design_matrix(train), train.y)
    return {
        "train": np.asarray(model.predict(design_matrix(train)), dtype=float).ravel(),
        "validation": np.asarray(model.predict(design_matrix(val)), dtype=float).ravel(),
        "test": np.asarray(model.predict(design_matrix(test)), dtype=float).ravel(),
    }


def _write_figure(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = list(dict.fromkeys(summary["information_set"]))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
    for ax, name in zip(axes.ravel(), sets):
        block = summary.loc[summary["information_set"] == name]
        wells = list(dict.fromkeys(block["well"]))
        models = list(dict.fromkeys(block["model"]))
        grid = np.full((len(models), len(wells)), np.nan)
        for i, model in enumerate(models):
            for j, well in enumerate(wells):
                hit = block.loc[(block["model"] == model) & (block["well"] == well), "WAPE"]
                if len(hit):
                    grid[i, j] = float(hit.iloc[0])
        image = ax.imshow(grid, aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(models)), [m.replace("_matched_to_cnn2d_lstm", "").replace("_matched_to_cnn", "") for m in models], fontsize=8)
        ax.set_xticks(range(len(wells)), [w.replace("NO 15/9-", "") for w in wells], rotation=30, ha="right", fontsize=8)
        ax.set_title(name)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.suptitle("Q1 validation WAPE by well")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    plan = _plan_commit()
    git = require_git_state()
    root = Path("outputs/stage2/q1")
    ckpt = root / "checkpoints" / git["git_commit"]
    ckpt.mkdir(parents=True, exist_ok=True)
    panel = load_panel_for_models()
    per_well_rows = []
    summary_rows = []
    choice_rows = []
    error_rows = []
    for name in SETS:
        print(f"Q1 set {name}", flush=True)
        batches = prepare_evaluation(panel, name)
        train, val, test = batches["train"], batches["val"], batches["test"]
        print(f"  samples train {len(train)} val {len(val)} test {len(test)} side {train.side}", flush=True)
        fixed = _fixed_predictions(panel, train, val, test)
        choice_path = ckpt / f"{name}_choice.json"
        if choice_path.exists():
            choice = json.loads(choice_path.read_text())
        else:
            trees = choose_tree_grid(train)
            named = {
                "ridge": trees["ridge"]["fold_wapes"],
                "xgboost": trees["xgboost"]["fold_wapes"],
            }
            for key, values in fixed.items():
                train_pred = values[0]
                named[key] = [
                    macro_wape(train.y[fold["pred_mask"]], train_pred[fold["pred_mask"]], train.wells[fold["pred_mask"]])
                    for fold in fold_slices(train.dates)
                ]
            winner, score = choose_reference(named)
            choice = {"winner": winner, "fold_mean": score, "trees": _jsonable(trees), "folds": {k: list(map(float, v)) for k, v in named.items()}}
            choice_path.write_text(json.dumps(choice, indent=2))
        print(f"  reference {choice['winner']} fold-mean {choice['fold_mean']:.4f}", flush=True)
        fixed_val = {key: values[1] for key, values in fixed.items()}
        reference = refit_reference(choice["winner"], train, val, choice["trees"], fixed_val)
        ref_splits = _reference_splits(choice["winner"], train, val, test, choice, fixed)
        choice_rows.append({"information_set": name, "reference": choice["winner"], "fold_mean_macro_wape": choice["fold_mean"], "n_train": len(train), "n_val": len(val), "n_test": len(test), "channels": " ".join(train.channels)})
        for split_name, batch in (("train", train), ("validation", val), ("test", test)):
            error_rows.append(split_error_row("stage2_q1", name, choice["winner"], split_name, batch.y, ref_splits[split_name]))
        for model in Q1_NETWORKS:
            seed_preds, seed_train, seed_test = [], [], []
            for seed in CONFIG["seeds"]:
                path = ckpt / f"{name}_{model}_seed{seed}.npz"
                saved = np.load(path) if path.exists() else None
                if saved is not None and {"pred", "train_pred", "test_pred"} <= set(saved.files):
                    pred = saved["pred"]
                    seed_train.append(saved["train_pred"])
                    seed_test.append(saved["test_pred"])
                else:
                    print(f"  train {model} seed {seed}", flush=True)
                    result = run_q1_network(model, train, val, CONFIG, seed, test=test)
                    pred = result["predictions"]
                    np.savez(
                        path,
                        pred=pred,
                        train_pred=result["train_predictions"],
                        test_pred=result["test_predictions"],
                        best_epoch=result["best_epoch"],
                    )
                    seed_train.append(result["train_predictions"])
                    seed_test.append(result["test_predictions"])
                seed_preds.append(pred)
            _seed_rows(per_well_rows, summary_rows, name, model, val, seed_preds, reference)
            mean_splits = {
                "train": np.mean(np.stack(seed_train, axis=0), axis=0),
                "validation": np.mean(np.stack(seed_preds, axis=0), axis=0),
                "test": np.mean(np.stack(seed_test, axis=0), axis=0),
            }
            for split_name, batch in (("train", train), ("validation", val), ("test", test)):
                error_rows.append(split_error_row("stage2_q1", name, model, split_name, batch.y, mean_splits[split_name]))
        _seed_rows(per_well_rows, summary_rows, name, choice["winner"], val, [reference], reference)
    per_well = pd.DataFrame(per_well_rows)
    summary = pd.DataFrame(summary_rows)
    error_table = pd.DataFrame(error_rows)
    root.mkdir(parents=True, exist_ok=True)
    per_well.to_csv(root / "per_well.csv", index=False)
    summary.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(choice_rows).to_csv(root / "references.csv", index=False)
    error_table.to_csv(root / "error_metrics.csv", index=False)
    _write_figure(per_well, root / "figures" / "wape_by_well.png")
    _write_markdown(root / "Q1.md", git, plan, per_well, summary, pd.DataFrame(choice_rows), error_table)
    save_json(
        {
            "git_commit": git["git_commit"],
            "clean_tree": git["clean_tree"],
            "plan_commit": plan,
            "test_scored": False,
            "error_metrics": "MAE, MSE, RMSE, and R2 on train, validation, and test. Test was not used to choose a model.",
            "config": CONFIG,
        },
        root / "run_meta.json",
    )
    print("Q1 done", git["git_commit"], flush=True)


def _num(value):
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def _jsonable(trees: dict) -> dict:
    return {
        "xgboost": {
            "params": {k: _num(v) for k, v in trees["xgboost"]["params"].items()},
            "fold_mean": float(trees["xgboost"]["fold_mean"]),
            "fold_wapes": [float(v) for v in trees["xgboost"]["fold_wapes"]],
        },
        "ridge": {
            "alpha": float(trees["ridge"]["alpha"]),
            "fold_mean": float(trees["ridge"]["fold_mean"]),
            "fold_wapes": [float(v) for v in trees["ridge"]["fold_wapes"]],
        },
    }


def _seed_rows(per_well_rows, summary_rows, name, model, val, seed_preds, reference) -> None:
    stacked = np.stack(seed_preds, axis=0)
    mean_pred = stacked.mean(axis=0)
    well_wape = []
    well_r2 = []
    for row in per_well_scores(val.y, mean_pred, val.wells):
        seed_w = []
        seed_r = []
        for pred in seed_preds:
            scored = {item["well"]: item for item in per_well_scores(val.y, pred, val.wells)}
            seed_w.append(scored[row["well"]]["WAPE"])
            seed_r.append(scored[row["well"]]["R2"])
        ref_row = {item["well"]: item for item in per_well_scores(val.y, reference, val.wells)}[row["well"]]
        per_well_rows.append(
            {
                "information_set": name,
                "model": model,
                "well": row["well"],
                "n": row["n"],
                "var_y": row["var_y"],
                "WAPE": float(np.mean(seed_w)),
                "WAPE_std": float(np.std(seed_w, ddof=1)) if len(seed_w) > 1 else 0.0,
                "R2": float(np.mean(seed_r)),
                "R2_std": float(np.std(seed_r, ddof=1)) if len(seed_r) > 1 else 0.0,
                "skill": format_skill(skill(float(np.mean(seed_w)), ref_row["WAPE"])),
            }
        )
        well_wape.append(float(np.mean(seed_w)))
        well_r2.append(float(np.mean(seed_r)))
    macros = [macro_wape(val.y, pred, val.wells) for pred in seed_preds]
    packed = summarize_prediction(val.y, mean_pred, val.wells, val.dates, reference)
    summary_rows.append(
        {
            "information_set": name,
            "model": model,
            "macro_wape": float(np.mean(macros)),
            "macro_wape_std": float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
            "median_wape": float(np.median(well_wape)),
            "macro_r2": float(np.mean(well_r2)),
            "median_r2": float(np.median(well_r2)),
            "pooled_mae": packed["pooled_mae"],
            "paired_mae_diff": packed["paired"]["point"],
            "ci_low": packed["paired"]["ci_low"],
            "ci_high": packed["paired"]["ci_high"],
            "skill_macro": packed["skill_macro"],
        }
    )


def _write_markdown(path, git, plan, per_well, summary, choices, error_table) -> None:
    lines = [
        "# Q1 validation",
        "",
        "Fixed hyperparameters. No tuning. Test was not used to choose a model.",
        "MAE, MSE, RMSE, and R² on train, validation, and test are in `error_metrics.csv`. Train is in-sample.",
        f"Plan commit `{plan}`. git_commit `{git['git_commit']}`. clean_tree `{git['clean_tree']}`.",
        "",
        "## References chosen on the four train folds",
        "",
        choices.to_csv(index=False),
        "",
        "## Macro mean, median, and paired MAE difference",
        "",
        "The interval is the 95 percent block bootstrap of mean(|error| − |reference error|). Negative favors the model.",
        "",
        summary.to_csv(index=False),
        "",
        "## Per well",
        "",
        per_well.to_csv(index=False),
        "",
        "## MAE, MSE, RMSE, and R²",
        "",
        error_table.to_csv(index=False),
        "",
    ]
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
