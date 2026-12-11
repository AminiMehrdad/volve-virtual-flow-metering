# Changes vs original manuscript

This table documents claims/numbers in the original submission versus the new auditable pipeline.
**We do not try to reproduce the old numbers.** Status values: `reproduced` | `not reproducible` | `replaced`.

## Integrity notice (required)

Numerical results previously reported in the submitted manuscript (including headline
LSTM–CNN R² ≈ 0.9947 / 0.9968 and sample sizes 8805 / 8957) are **invalid historical
claims**. They must **not** be treated as experimental evidence, success criteria, or
regression targets. The revision is rebuilt from Equinor Volve public daily production
data under a leakage-free, auditable protocol. Only artifacts under this repository’s
`outputs/` and `results/` with provenance metadata are admissible for the corrected paper.

| Manuscript claim | Manuscript value | New pipeline | Status | Reason |
|------------------|------------------|--------------|--------|--------|
| Processed row count | 8805 | 8626 kept (raw 15634 = 8626 kept + 7008 dropped) | replaced | Old pipeline undocumented; leakage + outlier smoothing; new counts are provenance-tracked |
| Alternate sample count | 8957 | not used | not reproducible | Inconsistent with 8805; never recovered from transparent filters |
| Complete-case sensors | (implicit) | 8626 kept rows; modeling uses operating / rate-eligible slices | replaced | Documented complete-case / flags; no silent drops |
| Image sizes | 5×5 / 6×6 / 7×7 mixed | single pad-to-next-square (deferred to NN stage) | replaced | Reviewer-required consistency; NN not run yet |
| Split protocol | undocumented | global calendar `C_73_9_18` (2015-03-31 / 2015-08-31), ~73/9/18 | replaced | Chronological global cutoffs; locked; F-1 C train op=263 flagged |
| Scaler fit | before split | train-only (classical baselines) | replaced | Leakage fix |
| Outlier handling | IsolationForest + prev/next mean | removed; causal flags only; hours clip/exclude policy | replaced | Future-leak + physically meaningful events |
| Target definition | “oil rate” ambiguous | Task A: `BORE_OIL_VOL`; Task B: `rate_per_hour` on operating days | replaced | Reviewer clarification |
| Same-day gas in “forecast” | used | Task A0 only; Task B forbids same-day fluids | replaced | Honest VFM vs forecast split |
| Headline validation R² (LSTM-CNN) | 0.9947 / 0.9968 | NN not run; Task A0 `oil_gas_ratio_causal` TEST pooled R²=0.9982 | not reproducible / replaced | Old R² inflated by leakage + same-day gas; new A0 shows trivial gas–oil pathway |
| Tables 4–7 hyperparams | hand-reported; Table 7 copy of Table 6 | regenerated from `make_tables.py` + `run_meta.json` | replaced | Must come from logs/CSVs only |
| PSO vs classical claim | PSO superior (no comparison) | classical ridge/elastic/XGBoost grids first (val-selected); PSO deferred | replaced | Fair comparison required |
| Multi-seed mean±std | absent | Classical ≥5 seeds + A1 deep val multi-seed; see `results/tables/table_*multiseed*` | replaced | Done on Dec 28 rebuild path |
| SHAP as causation | implied | deferred; predictive importance only | replaced | Reviewer caution |
| Well one-hot in LOWO | unclear | disabled for LOWO; pooled one-hot reported separately | replaced | Fair LOWO schema |
| GOR naming | “GOR” ~0.0066 | renamed `oil_gas_ratio` (= oil/gas ≈ 0.0066); GOR≈150 | replaced | Correct petroleum definition |
| Volume metering claim | treated as independent | **consistent with allocation** (not confirmed in Equinor public docs) | replaced | Evidence quoted in BASELINE_REPORT |

## Key new baseline numbers (TEST, split locked; from `outputs/baselines/baseline_metrics.csv`)

| Quantity | New pipeline value | Notes |
|----------|-------------------|-------|
| A0 oil_gas_ratio_causal pooled R² | 0.9982 | Bar to beat for any “VFM” that sees same-day gas |
| A0 oil_gas_only pooled R² | 0.9885 | |
| A0 oil_gas_only F-14 single R² | −1.1693 | Source of the ≈−1.20 figure (not pooled one-hot linear) |
| A1 linear pooled R² | −2.8062 | Sensors-only VFM is hard |
| A2 xgboost_val_selected pooled R² | 0.9586 | Uses oil lags; not pure VFM |
| Task B persistence pooled R² | 0.9690 | Strong naive baseline |
| Task B elastic_net_val_selected pooled R² | 0.9683 | Closest classical; still does **not** beat persistence |
| Task B ridge_val_selected pooled R² | 0.9297 | Does not beat persistence |
| Task B linear_val_selected pooled R² | 0.9257 | Does not beat persistence |
| Task B xgboost_val_selected pooled R² | 0.3544 | Tree on lags does **not** beat persistence → CNN-LSTM not justified yet |

## Image-model inputs (2026-12-10, before Stage 1)

The manuscript CNN and CNN–LSTM were fed oil lags (`V_oil_1`…`V_oil_5`), calendar fields, and a well indicator, and the Tab2Img layout was fit on the whole table. Those oil lags are **removed** from `t0_core`, `t0_eng`, `t2_core`, and `t2_eng`. Definitions, the calendar-day window, and the 6285/765 row reconciliation (5370/628 samples; test count 1415, no test metrics) are in `docs/MODEL_INPUTS.md`. A2 baselines on the common validation rows still use oil lags, and they are labeled as a different information set.

## Stage 1b PSO gate (2026-12-10)

The PSO gate failed for the A1 primary arm (`t0_core`) with the fixed Stage 1b hyperparameters. Untuned networks did not beat the train-fold-chosen A1-window XGBoost reference under the rule in `docs/DECISION_GATE.md` (that file is unchanged). The result covers that information set, those default hyperparameters, and untuned networks against a grid-selected reference. It does not decide A0, A2, Task B, or any comparison of tuning methods. The locked test split was not scored.

## Withdrawn 5379-row Stage 1 fit (2026-12-10)

One H200 smoke-test fit trained on 5379 rows because hours above 24.5 were checked after scaling. That fit is withdrawn. The log and the reason are in `outputs/withdrawn/stage1_5379_hours_after_scaling/`. The corrected smoke test uses 5370 training rows and 628 validation rows. It is a smoke test, not a claim. Stage 1b does not tune on it.

## Integrity artifacts

| Artifact | Path |
|----------|------|
| Raw hash manifest | `data/RAW_MANIFEST.json` |
| Provenance | `outputs/PROVENANCE.csv` |
| Reconciliation | `outputs/RECONCILIATION.json` |
| Verify script | `scripts/verify_pipeline.py` |
| Table generator | `scripts/make_tables.py` |
| Baseline metrics | `outputs/baselines/baseline_metrics.csv` |
| Run metadata | `outputs/baselines/run_meta.json` |
