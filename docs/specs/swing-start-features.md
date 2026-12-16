# Multi-day starts versus short rebounds

Registered 2026-12-16 before scoring the features. TH-01 through TH-12 apply.

## Problem, objective and scope

The combined entry rule finds many starts but trades too many failed
recoveries. Identify information available at the signal close that separates
them. Use exactly the original `either_lock` candidate tickets, including
unfunded alerts. Apply filters downstream, without resetting the signal
generator on rejection. No changes to production, overheat, Telegram,
training jobs, exits or order routing.

## Maximum history and labels

Reuse [swing cycle](swing-cycle-replay.md) data, gap boundaries, execution,
10-slot accounts and 2017–23 / 2024–25 / 2026 splits through Dec 16 12 UTC.
The 105 spot pairs include incomplete histories. Check input hashes and
original ticket totals. Never cross a split or gap to resolve outcomes.
Prior studies used these dates. This is a chronological diagnostic only.

* Early means the actual next open fits inside the first log-price third
  before first crossing on a confirmed 4+ day, ≥8% and ≥4 daily SD upswing.
  Report per-ticket precision separately from distinct trend coverage.
* A short rebound is a non-early candidate gaining at least 0.25 daily SD
  on a close within 24h after entry but back at or below entry at 72h.
  Other outcomes stay in the overall denominator. Also measure a separate
  forward continuation, 96h close above entry by ≥1 daily SD after costs.
  Use log changes and SD at decision. Require known swing and 96 contiguous
  future hours for this common comparison. Censored data remain unknown.
* Score the original early-to-peak cycles on their own historical denominator
  with the exact prior exits and no 96h requirement. Keep the full cash,
  BTC and double-cost comparisons on identical dates and symbols.

## Frozen comparison

Use only closed candles, including the decision close. Test volume versus
previous activity, signed volume, contraction, candle wick and size,
higher lows, distance to lows/highs and moving average, short and medium
returns, trend smoothness, age of low, volatility, relative strength, BTC
direction and breadth. Learn each feature's direction and quartile cutoff
only in discovery. Choose the tail with greater early precision there.
Report all tails including failures, relative to the same available sample.
Check simultaneous market effects by comparing against same-UTC-day peers.

Compare a two-of-three vote using the best discovery tail per family then
the strongest three families by early precision, and two L2 logistic
scores fitted on discovery alone (early vs all, early vs short rebounds).
Use fixed discovery top quintile cutoffs. Compare against all alerts in
both later windows. No test-based refitting. Report monthly block bootstrap
intervals for the change in early precision and rebound fraction. These
intervals are descriptive given multiple correlated comparisons.

## Acceptance, trade-offs and rollback

Flag a descriptive separator only when early precision rises and rebound
fraction falls in both later periods, each with at least 100 selected
resolved tickets. A trading shortlist also requires better full-cycle
precision, no loss in funded full cycles, and positive shared net above
BTC including stress in both periods. Thin evidence stays unknown. Timing
labels can mechanically favour shallow moves. Check the independent 96h
outcome before interpreting them. Historical membership, dependence and
fixed costs limit generalisation. Require actual candidate replay, fresh
forward shadow and bounded canary before any production proposal.
Rollback is to stop the offline command. No persistent model is loaded.

## Exploratory follow-up

BTC 24h return alone met the descriptive sign check in both later windows.
Its monthly intervals span zero and this screen missed TRX on Dec 8. Keep
all primary outputs and selection unchanged. Show the same account and
entry checks for this tail, and test a TRX-motivated exception separately
and as a union with BTC strength. The exception requires nonpositive BTC
return, positive relative and absolute 24h strength, rising daily lows,
48h R² ≥ 0.65 with a positive fitted slope, positive signed volume, and
smaller average relative range over the prior day than the preceding six.
Also check the primary all-ticket score OR the exception. Show this on all
dates as post hoc only. Do not use these comparisons for promotion.

## Verification and decision

Run `pyembed/python.exe files/audit_swing_start_features.py` after the
referenced cycle replay. Local evidence is in
`.runtime/swing_starts_20261216/{frozen,discovery,validation,test,verdict}.json`.
The input hashes, 25,753 original tickets, cycle counts and both fixed-cohort
accounts matched the reference. The common 96h sample has 11,468 / 9,444 /
4,476 tickets. All primary feature and screen rows reproduced after adding
the exploratory checks.

REJECT for trading. The discovery BTC cutoff (24h log return ≥0.03206)
passed the descriptive check but both monthly intervals included zero.
The all-ticket logistic score raised early hits from 1,236/9,444 to
358/2,348 in validation and 524/4,476 to 216/1,244 in 2026. The rebound
rates moved from 1,952/9,444 to 480/2,348 and 1,057/4,476 to 261/1,244.
The 96h continuation fraction fell in validation. Funded full cycles fell
from 24 to 16 and 13 to 7. Neither account beat cash. The independent
rise exception admitted the unfinished TRX case but had only 5 early hits
and 22 rebounds among 59 resolved 2026 tickets. Evidence for it is thin.
