# Stage 2 plan

Written before any Stage 2 training. This file is not edited after the commit that precedes the runs. Deadline for every experiment in this plan: 2026-12-20. Priority is Q1, then Q2, then Q3. If Q1 and Q2 have not both finished by 2026-12-18 23:59 Asia/Tehran, Q3 is skipped and reported as not run.

`docs/DECISION_GATE.md` is not edited. The locked test split is not scored. No model, seed, or hyperparameter is chosen from the test split, and none is changed after a validation number is seen except where this plan already says validation is scored once on a frozen configuration.

## What Stage 1b already decided

Stage 1b selected target T0. The selector was not one network. It was the unweighted mean, across CNN, CNN2D-LSTM, BiLSTM, the matched MLP, and the matched UniLSTM, of each family's four-fold macro WAPE on `t0_core`. Those scores were T0 0.8442, T1 0.9375, T3 0.9126. Folds 2 and 3 alone would have preferred T3. The written rule used the four-fold mean and was not overridden. That average is not reused as a selector in Q3a.

The PSO gate failed on A1, default hyperparameters, untuned networks versus the train-fold-chosen A1-window XGBoost. That failure is recorded in `docs/CHANGES_VS_PAPER.md`. It does not decide A0, A2, Task B, or tuning methods.

## Shared rules

- Panel, split, and window policy are the Stage 1b calendar windows: 10 consecutive calendar days of one well, every date present, prediction day operating, raw hours above 24.5 dropped before scaling. Windows that contain a shut-in or partial day are kept, with `is_shutin` and `is_partial` as a mask and not as pixels.
- Split `C_73_9_18`: train through 2015-03-31, validation through 2015-08-31. Test rows may be counted. They are not scored.
- Scaler, medians, and arrangements are fit on training rows only.
- Network defaults, unless a Q2 trial replaces them: Adam, learning rate 0.000938, weight decay 0, MSE, unscaled target, linear output unit, batch 64, maximum 40 epochs, patience 8. Epoch selection uses the last 10 percent of unique fitting dates, then a fresh refit on all fitting dates for that epoch count. This is the Stage 1b protocol. Q2 trials use a different fitness holdout, stated under Q2.
- Seeds for network repetitions: 0, 1, 2, 3, 4.
- Per-well table plus the unweighted mean and the median across the five wells. Pooled MAE is reported with a paired block-bootstrap interval against the best reference of the same information set. The paired series is absolute error of the model minus absolute error of the reference, using the mean prediction across seeds. Blocks are 14 consecutive validation samples inside one well, 1000 resamples, bootstrap seed 0, 95 percent percentile interval. Blocks do not cross wells.
- Skill is `1 - WAPE_model / WAPE_reference` on the same slice. Values below −10 are printed as `<-10`.
- Every result file records a non-null `git_commit` and `clean_tree`. A clean tree means that commit and no dirty tracked files.
- Outputs: `outputs/stage2/q1/`, `outputs/stage2/q2/`, `outputs/stage2/q3/`.

## Q1 — manuscript setting, fixed hyperparameters

No tuning. Four information sets, same windows.

| Set | Inputs | Target |
|-----|--------|--------|
| A0 | Same-day 8 sensors, `BORE_GAS_VOL`, `BORE_WAT_VOL`. No oil, no calendar. | `BORE_OIL_VOL` (Sm³/day) on the prediction day |
| A2 | The A1 8-sensor window plus oil lags 1–10 | same volume |
| P | The A0 channels plus oil lags 1–10 | same volume |
| B | Lags only: the 10-day window ends on day t and the target day is t+1. Channels are the 8 sensors, gas, water, and oil, all from dates ≤ t. | `rate_per_hour` at t+1, and only when t+1 is operating with finite rate |

Oil lag k is `BORE_OIL_VOL` on calendar day t−k of the same well. A missing lag is filled with the training median of that lag, then scaled. Calendar fields, cumulative production, and well one-hot columns are not inputs. P is the manuscript feature idea without those three, and it is the Q2 manuscript set. That choice is made here, not from Q1 validation.

Image channels are the daily series only. Oil lags are a separate vector of length 10 in fixed lag order, concatenated after pooling for the CNN, at the head for CNN2D-LSTM and the LSTMs, and beside the flattened window for the MLP and the trees. They are not pixels. Arrangement of daily channels is by absolute Pearson correlation with the training target on operating training rows. Padding is zero. A0 and P daily channels are 10, so the image is 4×4. A2 daily channels are the 8 A1 sensors, so the image is 3×3. B daily channels are 11, so the image is 4×4.

Models: CNN, CNN2D-LSTM, BiLSTM, matched MLP, matched UniLSTM. Five seeds. The matched widths are chosen by parameter count on training shapes only, as in Stage 1b.

References, fit on training rows only:

- `oil_gas_ratio` on A0 only: same-day gas times the well's previous operating oil/gas ratio. The ratio updates after the row. It does not use same-day oil.
- Ridge and XGBoost on every set. The small grid below is scored on the four Stage 1b train-only folds (cuts from `LinearXGBoostLinear._date_cuts`, first cut 0.40). The chosen cell is the lowest fold-mean macro WAPE. Tie inside XGBoost: smaller `n_estimators`, then smaller `max_depth`, then smaller `learning_rate`. Tie inside ridge: smaller `alpha`.
- Persistence: last operating `BORE_OIL_VOL` strictly before t for A0, A2, and P. Last operating `rate_per_hour` strictly before t+1 for B.
- Seven-day moving average on B only: mean of the most recent up to seven operating-day rates on dates ≤ t. Fewer than seven uses however many exist. None uses the training median of operating rate.

XGBoost grid, eight cells: `n_estimators` in {100, 200}, `max_depth` in {3, 4}, `learning_rate` in {0.05, 0.1}. Fixed: `subsample` 0.8, `colsample_bytree` 0.8, `min_child_weight` 1, seed 0, `n_jobs` 1. Ridge grid: `alpha` in {0.1, 1, 10}.

The best reference of a set is the lowest fold-mean macro WAPE among that set's chosen ridge, chosen XGBoost, persistence, and the set-specific baseline (`oil_gas_ratio` on A0, the seven-day average on B). Tie order: persistence, then the set-specific baseline, then ridge, then XGBoost. Validation is scored once after this choice. The paired interval uses that reference.

Report, for each set and model: per-well WAPE, per-well R² with the target variance, macro mean, median, pooled MAE, and the paired interval versus that set's reference. Network WAPE is the mean across seeds, with the sample standard deviation.

## Q2 — hyperparameter comparison

This answers whether PSO beats random search and Optuna on a shared budget. It is not a claim that a network beats XGBoost.

Methods: PSO, random search, Optuna TPE, and the fixed default. The three searches share one search space, one fitness, and one hard cap of 12 full train-and-evaluate runs per repetition. Random search and Optuna always use 12. PSO uses the same cap. The GDM criterion may stop PSO early: after an iteration index greater than 1, if the mean absolute difference among personal-best fitness values is below 0.005, PSO stops and the unused evaluations are not given to anyone else. The fixed default is not a search. It is one pre-declared configuration, trained once per repetition.

Fitness is macro WAPE on a chronological inner holdout: the last 15 percent of unique training dates. Those dates are not validation. Each trial trains for 15 epochs on the earlier 85 percent, with no early stopping and no validation loss. The final configuration of a repetition is refit for 15 epochs on all training dates. Validation is scored once on that refit.

Targets of tuning: CNN2D-LSTM and XGBoost. Both use the three search methods and the same cap of 12. Information sets: the A1 primary arm (`t0_core`, volume target) and P from Q1. P is fixed above as the manuscript match.

CNN2D-LSTM space:

- `learning_rate`: float, log-uniform, 1e-4 to 3e-3
- `lstm_units`: integer, 32 to 128
- `dense_units`: integer, 32 to 128
- `dropout`: float, uniform, 0 to 0.3, applied to the LSTM output before the dense head
- `batch_size`: {32, 64}

Convolution widths stay 16 then 32. Dropout 0 leaves the Stage 1b head.

XGBoost space:

- `n_estimators`: integer, 50 to 300
- `max_depth`: integer, 2 to 6
- `learning_rate`: float, log-uniform, 0.01 to 0.3
- `subsample`: float, 0.6 to 1
- `colsample_bytree`: float, 0.6 to 1
- `min_child_weight`: integer, 1 to 10

Fixed defaults, one evaluation each: CNN2D-LSTM learning rate 0.000938, LSTM 64, dense 64, dropout 0, batch 64. XGBoost `n_estimators` 200, `max_depth` 4, learning rate 0.05, `subsample` 0.8, `colsample_bytree` 0.8, `min_child_weight` 1.

Five repetitions, seeds 0, 1, 2, 3, 4. The repetition seed is the seed of that method's sampler and of the network or tree. Log best-so-far fitness against evaluation index, wall time, and the number of evaluations.

Report validation WAPE and MAE as mean ± sample standard deviation across the five repetitions. The network-versus-XGBoost interval is the same block bootstrap as Q1, using the mean prediction across repetitions, and it is labeled as a comparison of two tuned models on one information set. PSO beats random search, or Optuna, when its validation WAPE is strictly lower on at least 3 of the 5 repetitions. Ties do not count as wins.

## Q3 — exploratory

Every Q3 table is labeled exploratory. Nothing in Q3 is chosen from validation. If this section is skipped, the reason is the deadline rule above.

### Q3a targets

Score T0, T1, and T3 on the four train-only folds with all five networks, one seed (0), under the Stage 1b protocol. T1 is the residual target on `t0_core`. T3 is the residual target on `t2_core`. The well mean is recomputed from training panel rows on or before the fold's last training date. Rows whose well has no such history are dropped for every target so the row set matches.

The selection score is the CNN2D-LSTM fold-mean macro WAPE only. The other four networks are reported and do not vote. Lowest score wins. Ties go to T0, then T1, then T3. Validation of the winner is reported once and is not used to change the winner.

### Q3b arms

`t0_eng`, `t2_core`, and `t2_eng`, on the A1 volume target T0. Models: ridge with alpha 1, XGBoost at the Stage 1b defaults (200 trees, depth 4, learning rate 0.05), and the five networks with five seeds. Report every arm. Choose none.

### Q3c carry-forward

On the four train-only folds, compare A1-window XGBoost at the Stage 1b defaults with and without carry-forward. The 803 missing dates are absent from the raw sheet. Their inputs are constructed: copy the latest earlier panel row of the same well, or the training median if none exists, set the missing-day mask, and set shut-in and partial flags to 0. Targets are never imputed. A constructed row is not a prediction day.

Adopt the mask only if its fold-mean macro WAPE is strictly lower. If it is adopted, rebuild the panel, record the new content hash, and refit the A1 references once (ridge, the Q1 chosen XGBoost cell, persistence). That rebuild does not replace the Q1 tables.

### Q3d F-12 alone

Well `NO 15/9-F-12 H`, A1 `t0_core`, target T0, Stage 1b protocol, five seeds. Training rows are that well's training samples only. The scaler and arrangement are refit on that well's training rows. Validation rows are the same F-12 validation dates as the pooled model. The pooled arm is the Stage 1b five-seed prediction already stored for this well, not a new fit. The question is whether the F-12 sequence-network WAPE near 0.15, against the pooled reference near 0.64, remains when the network is trained on F-12 alone.
