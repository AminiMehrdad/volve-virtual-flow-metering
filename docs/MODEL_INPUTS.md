# Model inputs (locked before Stage 1)

**Task:** A1, same-day sensor-only virtual flow metering. Target `BORE_OIL_VOL` (Sm³/day).  
**Split:** `C_73_9_18` (`train_end=2015-03-31`, `val_end=2015-08-31`).  
**Primary arm:** `t0_core`, declared in `configs/model_inputs.yaml` before any training.  
`t0_eng`, `t2_core`, and `t2_eng` are ablations. They are not chosen from validation or test.  
**Not this task:** Task B (1-day-ahead forecast). This file does not build Task B inputs.

The manuscript's oil lags, gas/water volumes, calendar fields, cumulative production, and well one-hots are not features of these arms. See `docs/CHANGES_VS_PAPER.md`.

## Window

A sample for prediction day `t` is **10 consecutive calendar days** of one well, `t-9 … t`, and every one of those dates must exist in the panel.

Missing dates are not skipped. If any date in `t-9 … t` is absent:

- all missing dates fall before the well's first panel date → `warmup_insufficient_calendar_history`
- otherwise → `calendar_gap_in_window`

Shut-in and partial days that **are** in the panel stay in the window. Their sensor values are the recorded values. `is_shutin` and `is_partial` are an explicit mask of shape `(10, 2)` passed to the sequence models. They are not pixels, so `t0_core` stays an 8-sensor 3×3 image. The prediction day itself must be operating (`is_operating`), so the same-day CNN and the linear stack see an operating day. Hours `> 24.5` are dropped (`hours_gt_24_5`). That check uses the raw hour, before the train-only scaler is applied.

Fraction of **kept** samples whose 10-day window contains at least one shut-in day:

| split | samples | fraction |
|---|---:|---:|
| train | 5370 | 0.0862 |
| val | 628 | 0.0796 |
| test | 1415 | 0.1117 |

Test figures in this file are counts only. No test labels and no test metrics are computed.

## Deltas (t2 only)

For a sensor `x` on well `w`:

- no previous panel row: `Δx = 0`, `days_since_prev_row = 0`
- otherwise `Δx = x_t - x_prev` and `days_since_prev_row = (date_t - date_prev)` in calendar days

`x_prev` is the previous **observed** row, not an imputed calendar day and not the last operating day. A one-day step has `days_since_prev_row = 1`. A restart after a hole keeps the raw difference and the gap length (a 20-day hole is 20, not 20 filled days). The delta is not divided by the gap. Nothing after `t` is used.

`days_since_last_operating` is the number of calendar days since the last operating row of the same well, and 0 when the row itself is operating. If the well has not operated yet, it is the number of calendar days since that well's first panel date.

A restart day is a valid sample only when `t-9 … t` are all present. The unit test `test_deltas_across_one_day_and_twenty_day_gaps` checks a 1-day step, a 20-day step, and that the restart day is dropped as `calendar_gap_in_window`.

## Arms and targets

| Arm | Role | Features | Image |
|---|---|---|---|
| `t0_core` | **primary** | 8 raw sensors | 3×3 |
| `t0_eng` | ablation | 8 sensors + E1–E8 below | 4×4 |
| `t2_core` | ablation | `t0_core` + 4 deltas + 2 gap features | 4×4 (14 features, 2 pad pixels) |
| `t2_eng` | ablation | `t0_eng` + 4 deltas + 2 gap features | 5×5 (22 features) |

Sensors, in order: `ON_STREAM_HRS`, `AVG_DOWNHOLE_PRESSURE`, `AVG_DOWNHOLE_TEMPERATURE`, `AVG_DP_TUBING`, `AVG_CHOKE_SIZE_P`, `AVG_WHP_P`, `AVG_WHT_P`, `DP_CHOKE_SIZE`.

Engineered features (`eps = 1`):

| Name | Formula |
|---|---|
| `choke_opening_frac` | `AVG_CHOKE_SIZE_P / 100` |
| `hours_frac` | `ON_STREAM_HRS / 24` |
| `P_bh_minus_whp` | `AVG_DOWNHOLE_PRESSURE - AVG_WHP_P` |
| `P_whp_plus_dp_tubing` | `AVG_WHP_P + AVG_DP_TUBING` |
| `P_recon_error` | `AVG_DOWNHOLE_PRESSURE - (AVG_WHP_P + AVG_DP_TUBING)` |
| `temp_dh_minus_wh` | `AVG_DOWNHOLE_TEMPERATURE - AVG_WHT_P` |
| `orifice_proxy` | `choke_opening_frac * sqrt(max(DP_CHOKE_SIZE, 0))` |
| `whp_over_choke` | `AVG_WHP_P / (AVG_CHOKE_SIZE_P + 1)` |

Deltas are `d_AVG_WHP_P`, `d_DP_CHOKE_SIZE`, `d_AVG_CHOKE_SIZE_P`, `d_AVG_DOWNHOLE_PRESSURE`.

Pixel order is `|Pearson correlation|` with Train `BORE_OIL_VOL`, fit on operating Train rows only. Padding pixels are 0. Scaler and medians are fit on those same rows. Adjacency is artificial.

**T0 target (oil):** `y = BORE_OIL_VOL`. The target is not scaled. The inverse transform is the identity.

**T1 / T3 target (residual):** `b_w` is the mean of Train `BORE_OIL_VOL` for well `w`. `y = BORE_OIL_VOL - b_w`. Inverse: `ŷ_oil = ŷ_residual + b_w`. T1 uses a t0 image. T3 uses a t2 image. `b_w` is undefined for a well that is absent from Train, and it cannot represent a decline that is not in Train. Stage 1 trains the oil target on `t0_core` only.

## Row reconciliation

Panel rows are the locked 8626-row table. The old 5804/628 figures were **samples** from 10 consecutive *observed* rows, which silently jumped calendar holes. Those samples are withdrawn. The chain below is the calendar-day rule.

`6285 - 437 - 9 - 44 - 425 - 0 = 5370` train samples.  
`765 - 137 - 0 - 0 - 0 - 0 = 628` validation samples.  
Test: 1576 rows → **1415 samples**. Counts only.

| Well | Split | Rows | Non-operating | Hours>24.5 | Warm-up | Calendar gap | Shut-in window dropped | Samples |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F-1 C | train | 345 | 82 | 1 | 9 | 0 | 0 | 253 |
| F-1 C | val | 153 | 94 | 0 | 0 | 0 | 0 | 59 |
| F-1 C | test | 219 | 103 | 0 | 0 | 0 | 0 | 116 |
| F-11 H | train | 613 | 15 | 1 | 8 | 24 | 0 | 565 |
| F-11 H | val | 153 | 4 | 0 | 0 | 0 | 0 | 149 |
| F-11 H | test | 383 | 8 | 0 | 0 | 0 | 0 | 375 |
| F-12 H | train | 2520 | 178 | 4 | 9 | 189 | 0 | 2140 |
| F-12 H | val | 153 | 4 | 0 | 0 | 0 | 0 | 149 |
| F-12 H | test | 347 | 0 | 0 | 0 | 0 | 0 | 347 |
| F-14 H | train | 2369 | 111 | 3 | 9 | 196 | 0 | 2050 |
| F-14 H | val | 153 | 4 | 0 | 0 | 0 | 0 | 149 |
| F-14 H | test | 317 | 0 | 0 | 0 | 0 | 0 | 317 |
| F-15 D | train | 438 | 51 | 0 | 9 | 16 | 0 | 362 |
| F-15 D | val | 153 | 31 | 0 | 0 | 0 | 0 | 122 |
| F-15 D | test | 310 | 50 | 0 | 0 | 0 | 0 | 260 |
| ALL | train | 6285 | 437 | 9 | 44 | 425 | 0 | 5370 |
| ALL | val | 765 | 137 | 0 | 0 | 0 | 0 | 628 |
| ALL | test | 1576 | 161 | 0 | 0 | 0 | 0 | 1415 |

Every dropped row is in `outputs/model_inputs/PROVENANCE.csv` with `well`, `date`, `split`, and `reason`. The file has no targets and no sensor values. Warm-up is not 9 for every well because a non-operating day in the first nine panel rows is counted as non-operating, not as warm-up.

## Common validation rows

Every Stage 1 model and every baseline below is scored on these **628** validation samples (same wells, same dates, same order).

Baselines use fixed hyperparameters (Ridge `alpha=1`, XGBoost 200 trees, depth 4, learning rate 0.05). They are not tuned. A1 uses the eight scaled sensors. A2 adds oil lags 1–10; that is a different information set and is not the primary model. Persistence is oil on calendar day `t-1`, which exists for every kept window.

These baselines are the ones scored inside the Stage 1 run on the H200, on the same 628 rows as the neural models. XGBoost is the H200 build (the local sandbox build is not the reported table). The best equal-information baseline is **persistence** (R² 0.9848). The best baseline in the wider list is **A2 XGBoost** (R² 0.9926), which sees oil lags. Skill against both is in `outputs/stage1_primary_arm/val_metrics.csv`. Pooled target variance is 322730.

| Model | n | R² | MAE | RMSE | MASE | var(y) |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 628 | 0.9848 | 22.86 | 70.02 | 1.000 | 322730 |
| A1 linear | 628 | −0.0699 | 428.42 | 587.60 | 18.74 | 322730 |
| A1 ridge | 628 | −0.0516 | 427.74 | 582.55 | 18.71 | 322730 |
| A1 XGBoost | 628 | 0.7230 | 237.55 | 298.97 | 10.39 | 322730 |
| A2 linear | 628 | 0.9608 | 67.76 | 112.44 | 2.96 | 322730 |
| A2 ridge | 628 | 0.9608 | 67.94 | 112.47 | 2.97 | 322730 |
| A2 XGBoost | 628 | 0.9926 | 36.92 | 48.90 | 1.615 | 322730 |

## Linear + XGBoost meta-model

Out-of-fold predictions use expanding windows on unique **training** prediction dates. Random KFold is not used. With four folds the cuts start at 40% of the train dates and then move forward. Each fold fits only on dates strictly before its prediction block. The meta linear model sees those out-of-fold predictions. The final base models are refit on all training samples before validation prediction. Fold boundaries are written to the Stage 1 run log. Validation dates are not inside any fold.

## Checks

- Perturbing sensors on dates `> t` of the same well leaves the sample for day `t` unchanged.
- Every window is one well and contains only dates `≤ t`, with a 1-day step between successive rows.
- Rebuilding from the same panel and config reproduces the input-tensor hash.
