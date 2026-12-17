# Unified swing life cycle on 659 pairs

Offline protocol frozen 2026-12-17. TH-01 through TH-12. All data
previously seen. No deployment, CLX, real orders or notifications.
Reproduce with pyembed/python.exe files/audit_swing_lifecycle.py after
swing-coverage, swing-selection and swing-path. Stop runner for rollback.

## Population and objective

One chronological account and one UP proposal clock for all 105 design
and 554 other pairs with eligible histories. Check all 698 archives,
including inactive pairs. Require continuous four-hour data, 60 completed
days of volatility history and at least two bars from warm-up. No bar
bridges gaps. Reconcile the union to both frozen UP signal ledgers.
Preserve UP's own cooldown and virtual patient stops across variants.
Do not create new opportunities by advancing exits. Actual holdings
prevent concurrent same-symbol trades. Include symbols with zero triggers.
No AW-specific assumptions. Report full history, pre-2024 discovery,
2024-25 validation, 2026 test and continuous 2024 onward. Use all bars
to each pair's own cutoff. Compare BTC over the joint date range.

Same unique cycle as swing-transition. Rise >=4 days, >=8% and 4 daily
log SD confirmed by a 2.5 SD reversal. Enter within first third of
log gain by price and first crossing. Same-position profitable sale
within 24h of closing peak retaining >=80% of total price rise. Score
the actual BUY, never WATCH. Exclude censored outcomes from precision.
Track signal count, unknowns, early, timed, full, new and lost cycles,
coverage, precision and filled symbols. No completed label is a feature.

## All 32 combinations

* Base UP, confirmed recovery or early turn or base breakout followed
  by patient exit (swing-coverage), next-open fills.
* A. At 12h after actual buy classify persistence. Predict a close
  >=1 SD above buy on day four and at least three of four daily closes
  above buy. Use trailing volatility, ATR %, normalized daily and weekly
  momentum, volume ratio, efficiency, drawdown and first three candles'
  return, best and worst closes. Exit on predicted odds below the
  historical positive rate if still active.
* B. Separate WATCH and BUY. At 12h confirm only if final close above
  initial watch open, two or more closes above it and higher final low
  vs first bar. Reprice both entry and stops at confirmed buy.
* C. Reassess each four-hour close. Estimate probability of continuing
  1/2/3/5 days (higher terminal close with no interim decline beyond
  one current SD) by the 96 swing-path momentum, pullback and direction
  states. Smooth with 100 observations at the historical base rate.
  After peak gain >=2 SD exit when at least three horizons trail
  their base rates by >=5 percentage points. Minimum 10,000 outcomes.
* D. Four regimes at actual BUY, first applicable wins. Quiet SD <=3%,
  rebound >=3 SD below 7d closing high, acceleration 24h gain >=1 SD,
  other breakout. Replace patient 4 ATR / 85% retention with 5 / 80%,
  4 / 80%, 3 / 92% and 3.5 / 88% respectively. Retention arms at
  max(8%,4 SD) from buy. A/C can shorten these exits.
* E. Directly predict the complete cycle on the original UP signal,
  using the seven A trailing features and the original confirmed
  recovery flag. Require top training quartile, prioritize by score.
  Use the same WATCH score with B. Only train after both actual sale
  and resolution of the corresponding swing. No future label grading
  at decision time. Missing E model abstains, missing A/C retain stop.

Annual expanding fits through Jan 2024, then freeze. A and E use
swing-refinement L2 logistic, >=300 rows and ten per class. C uses
all eligible bars. Do not tune. Use training-only thresholds. Compare
late forecast errors to prior. Include a same-month exact random
proposal control without replacement for B/E selection, identical
entry delays and exits, union cycles deduplicated. The control is
before account limits and includes all observable hypothetical entries
at that delay, including unconfirmed cases.

## Screening

10,000 USDT, up to ten positions, 10% per entry, 15 bp per side,
30 bp stress. Mark cutoffs at last close. Also write interrupted
positions off in stress. Archive ends are not executable trades.
Require both late windows >=100 known fills, more full cycles and
higher precision than baseline, plus above matched signal precision
for selection. For economics also require net above reference, BTC
and cash including stress and write-offs and <=25% drawdown. Preserve
failed and insufficient cases. Even success requires forward testing
on actual bot candidates with guardrails before any live change.

## Evidence

The full 2017-08-17 to 2026-12-16 archive produced 15,027 completed
rises from 1,475 usable segments. The other 554 pairs end by Nov 4.
657 symbols produced at least one UP event. Base booked 536 symbols,
B booked 551. Annual A/E fits first met minimum samples in 2020.
C forecast diagnostics are grouped by outcome time. All window
boundaries are exclusive and reset the portfolio. No artificial
extension of the shorter archive. The write-off sensitivity includes
its earlier endpoint when there is no sale before the joint cutoff.

For the full period base captured 56/3,650 resolved fills, A 79/7,553,
B 75/3,159, C 26/4,469, D 45/3,904, E 65/2,531 and ABCDE 14/2,857.
B before capital limits captured 586/24,246 signals vs 401.64 expected
from equal monthly draws of delayed proposals. Since 2024, B booked
34/1,484 vs base 15/1,568, net -88.99% vs -96.13%. The shared book
missed the Dec 6 TRX confirmation with ten occupied slots.
B, AE, BD, BE and BDE passed timing only. Other modifications
rejected. Even the highest full-period net (BD) was -53.11% with
93.71% drawdown. No deployment. Outputs under
.runtime/swing_lifecycle_20261217 are research data only.
