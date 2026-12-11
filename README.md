# Volve oil production (EGYR-D-26-02784)

Clean, runnable code for the Energy Reports study.
Run every command from this directory. The Equinor daily file is in `data/raw/`.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`environment.yml` is the optional CUDA environment for an NVIDIA machine.
On a laptop, use the venv above. Training falls back to CPU when CUDA is absent.

The result scripts refuse to start unless this folder is a git repository and the tracked files are unmodified. That records which commit produced each output file. After you publish this folder and someone clones it, that condition is already met. On a fresh copy that is not yet a repository:

```bash
git init
git add .
git commit -m "Reproducible Volve revision package"
```

Do not edit `docs/STAGE2_PLAN.md`. Stage 2 checks that file byte-for-byte against the pre-registered text.

## Check the code

```bash
pytest -q
```

Tests that need the processed panel skip until the data step below has been run. Run `pytest -q` again after that step if you want those checks too.

## Build the panel

```bash
python scripts/prepare_data.py --config configs/default.yaml
python scripts/apply_split.py
python scripts/verify_pipeline.py --skip-baselines
python scripts/save_tab2img_figures.py
python scripts/run_linear_xgb_hybrid.py
python scripts/run_shap.py
```

`save_tab2img_figures.py` writes the table-to-image figures to `outputs/figures/tab2img/`. The feature order is fit on training rows. The square is an encoding of the sensor window, not a reservoir map.

`run_linear_xgb_hybrid.py` fits linear regression, XGBoost, and the linear-plus-tree hybrid on the sensor-only arm. The hybrid's second stage uses expanding training folds only. It writes `outputs/classical/error_metrics.csv` and `outputs/classical/linear_xgboost_hybrid.png`, with MAE, MSE, RMSE, and R² on train, validation, and test. Test rows are scored after the fit and are not used to choose a model.

`run_shap.py` fits the same-day XGBoost models on train only and writes validation SHAP charts to `outputs/shap/`. Each set has `shap_bar.png` and `shap_summary.csv`. `shap_comparison.png` compares the eight sensors across those sets. The values are predictive importance, not a causal ranking. Test rows are not used.

This reads `data/raw/Volve production data.xlsx`, writes `data/processed/daily_with_split.csv`, and checks the raw-file hash. The locked split is `C_73_9_18` (train through 2015-03-31, validation through 2015-08-31). SHAP uses train and validation only.

## Reproduce the manuscript runs

CPU is enough. A GPU is used when PyTorch can see one. Stage 1b and Stage 2 Q1 train several networks for five seeds. Stage 2 Q2 is the long run: two information sets, two model families, and up to 12 evaluations for each search method and seed.

```bash
python scripts/run_stage1b.py
python scripts/run_stage2_q1.py
python scripts/run_stage2_q2.py
```

Each of those commands also writes `error_metrics.csv` in its output folder. The columns are MAE, MSE, RMSE, and R² for train, validation, and test. The test split is scored only after the model is already chosen. It is not used to pick a model, a seed, or a hyperparameter. Train numbers are in-sample.

Outputs:

| Command | Writes |
|---|---|
| `run_stage1b.py` | `outputs/stage1b/` — sensor-only arm, plus `error_metrics.csv` |
| `run_stage2_q1.py` | `outputs/stage2/q1/` — information sets A0, A2, P, and B, plus `error_metrics.csv` |
| `run_stage2_q2.py` | `outputs/stage2/q2/` — PSO, random search, Optuna, and the fixed default, plus `error_metrics.csv` |

Optional. Q3 is the exploratory section of the same pre-registered plan:

```bash
python scripts/run_stage2_q3.py
```

Classical baselines, separate from the network stages:

```bash
python scripts/run_baselines.py
python scripts/make_tables.py
```

## What this package is

The protocol for the numbers in the revision is Stage 1b plus Stage 2 Q1 and Q2. Rules that those scripts follow are in `docs/STAGE2_PLAN.md`, `docs/DECISION_GATE.md`, and `docs/MODEL_INPUTS.md`. `docs/CHANGES_VS_PAPER.md` records what changed relative to the original submission.

The locked test split is not a tuning set. Do not score it to choose a model, a seed, or a hyperparameter.
