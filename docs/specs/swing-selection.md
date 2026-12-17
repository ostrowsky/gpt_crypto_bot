# Five tests of broad swing selection and exhaustion

Frozen 2026-12-17 before calculation. Offline TH-01 through TH-12. Use
all 32 subsets of ABCDE. No retuning. The reference is UP in
[swing-coverage](swing-coverage.md). Same ten accounts by group and
period, same unique cycle definition, same previously examined history.
Replay all available 4h bars from the archive plus their original volume.
Source digests must match. No CLX, no production or Telegram changes.

## Research design

Freeze the broad UP proposal stream per window, including the original
symbol lockouts after skipped entries or earlier sales. Buyers never
see the eventual sale date or a label. Use closed bars and next opens.
Each selected component A-D gets equal weight in its subset. Rank each
against prior external training observations by empirical percentile.
Admit the top 15% by historical composite cutoff, not the top 15% in
the future. On concurrent signals favor larger scores, then core and
symbol. E alone and the reference keep all proposals and original ties.
Missing component or insufficient training means abstain.

* A, persistence of demand. Over 24h combine up-volume share, fraction
  of positive closes, and volume dispersion across bars (penalize a
  single spike). OHLCV proxy, no trade-side data.
* B, relative strength. Combine 1 and 3 day log returns minus the mean
  of BTC and median observed coin returns on the same clock, scaled by
  trailing daily SD. Require BTC and >=10 observed symbols for each.
* C, recovery structure. Combine higher lows over 24h, drawdown from
  48h highest close and position inside the 48h high-low range.
* D, duration forecast. Predict sustained growth at 3, 5, 7 and 14 days
  with one multi-output CatBoost regression, fixed depth 4, 100 trees,
  learning rate .06. Target is a positive closing gain of at least 0.5
  entry SD at that horizon with at least two thirds of intervening daily
  closes above entry. Clip scores to [0,1], average across horizons.
  Use only price path, range, volatility and momentum as predictors.
  Train on external full-history proposals at annual boundaries with
  all 14 days observed strictly before cutoff, >=500 examples. Freeze
  the 2024 fit, percentile ranks and thresholds for later years. Report
  Brier scores against training prevalence. This is not a calibrated
  probability of holding the position for that many days.
* E, exhaustion warning. Keep the patient exit as backstop. From the
  fourth day require peak gain from entry >= max(6%, 3 log SD), a close
  within one ATR of the peak, and at least two signs of exhaustion:
  lower close, rejection in upper wick (>=40% of range), falling volume
  vs the preceding six bars (<=70% of mean). Sell next open. Exclude
  missing exits and unconfirmed labels from timing scores.

## Evaluation and guardrails

Test each group separately over its full archive, before 2024, 2024-25,
2026 and uninterrupted from 2024. For a matched count diagnostic draw
the same number of broad proposals without replacement in each calendar
month using the same exit. Compute expected unique full cycles and expected
resolved count. Compare precision to their ratio. Keep warm-up and unknowns
visible. No claim of a fresh holdout. Use the prior account conventions,
10,000 USDT, 10 slots, 10% per position, 15 and 30 bp per side, with
interruption write-off sensitivity and BTC. Require >=100 resolved
portfolio entries, higher portfolio full count and precision vs UP, plus
signal precision above matched random in BOTH external late windows to
shortlist for shadow only. Require net above UP, cash and BTC including
stress and <=25% drawdown for economic interest. Actual-candidate forward
results are mandatory before deployment. No promotion. Roll back by
stopping the offline program.

## Replay record

Run `pyembed\python.exe files\audit_swing_selection.py` after swing-coverage.
Runtime outputs go to `.runtime/swing_selection_20261217`. Broad proposals
come from each window's reference ticket ledger. Only the E overlay can
advance a sale. Missing entries are not manufactured on early exits.
Annual fits began in 2021 (953 eligible rows), then 1,996 in 2022,
10,522 in 2023 and 17,312 in January 2024. Earlier filtered strategies
remain in cash. The base and E have no selection warm-up. If all proposals
are admitted the matched-count control is identical by construction.

UP reproduced across both groups and all five windows. Of 31 alternatives
only DE cleared the external shadow screen. In 2024-25 and 2026 its
account captured 16 and 11 full cycles vs 7 and 7. In continuous 2024
onward it had 27/1,207 resolved portfolio entries vs UP 15/1,491.
With no capacity limit it captured 70 unique full cycles on 3,887 resolved
proposals (1.80%, matched expectation 1.52%) vs 445/31,843 for UP.
DE lost 77.47%, with 88.54% drawdown. On the design account DE had
15 cycles vs UP 23. All four duration Brier scores were worse than the
prevalence baseline on the 31,262 mature external rows from 2024 onward.
No variant qualified economically. This is exploratory evidence only.
