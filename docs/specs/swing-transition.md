# Swing transitions and remaining potential

Offline exploratory factorial frozen 2026-12-17. TH-01 through TH-12.
Use all available four-hour bars and the frozen swing-path cohorts.
All periods have been examined before. No CLX or production changes.

## Signal design

Run all 32 subsets on each of two separate accounts. On the design
symbols keep AW + S first in line and add any qualifying A/B/C from
the independent broad UP scanner (confirmed recovery or turn or base
breakout, swing-coverage). Same-time same-symbol ties belong to AW.
Additions use zero risk margin and the same adaptive sizing as AW.
On the other symbols use UP as the reference. With A/B/C active take
the union of matching UP candidates. Preserve original UP lockouts and
order. No hindsight use of capacity, future gaps or grade. No inference
about earlier entries outside this source universe.

* A. Regime change before higher timeframe confirmation. Prior 72h
  return ending 24h ago negative, current daily return positive,
  current close still below the seven-day high by at least one daily
  log SD, and the common daily return improving vs a day ago.
* B. Accumulation. Prior 48h mean fractional high-low range below
  previous five days, higher minimum in second 24h, more than half
  of volume in prior 48h on candles closing in their upper half.
  This OHLCV measure approximates absorption. Exclude breakout candle.
* C. Relative leadership. Both 24h and 72h returns above both BTC
  and the equal blend of BTC and cross-sectional median, daily excess
  over the blend >=0.5 SD while daily BTC return <=0.
* D. Estimate P(close at 3, 5, 10 days >= one entry SD above buy).
  Use three regularized logits on the seven swing-refinement features
  plus regime, compression, absorption and leadership inputs. Keep
  top training quartile of mean probabilities on all enabled inputs.
  Missing features or fit imply abstention. Never fit on AW labels.
* E. From max(6%,3 entry SD) closing gain, estimate P(exceeding the
  running peak by 0.25 SD within 48h). Train on armed bars through
  original patient exit, using acceleration, close location, up-volume
  change, momentum divergence from peak, peak gain, pullback and age.
  Sell at next open when probability <35%, otherwise retain the
  original exit. Missing forecast retains original. No delayed sales.

Train annually on external UP, 2018-2024 expanding, freeze Jan 2024.
Require 300 complete rows and 10 of each class. Purge 60 bars D and
12 bars E relative to decision open. Compare Brier loss to historical
prior. Features use only closed bars before decision open. Each armed
bar is a diagnostic observation, not an independent transaction.

## Evaluation

Reconcile both baseline replays. Unchanged full cycle and unknown
definitions from swing-refinement. Require >=4 days, >=8% and 4 SD
rise confirmed by 2.5 SD reversal, early by price and first crossing
of 1/3 log gain, profitable same-position sale +/-24h from closing
peak retaining >=80% of price move. Count distinct symbol/peak pairs.
Compare proposals with exact expected unique cycles at same monthly
draw count without replacement, same exit and separate AW/UP pools.
Keep controls distinct from funded portfolio fills. No forecast claim
from a portfolio result or vice versa. Report E on fixed tickets too.

10,000 USDT, ten positions, 15/30 bp per side. Preserve original
account rules per population, external fixed 10% allocation and
write-off stress for breaks. Compare 2024-25 and 2026 separately,
continuous 2024 onward and maximum history (design chained at 2024).
Require at least 100 resolved fills each late period, higher funded
full count AND precision in both and above matched proposal control
for selection. Economic screen additionally requires net > reference,
cash and BTC including stress, and drawdown <=25%. Never promote from
this research. Require forward actual-candidate verification and
guardrails first. Stop offline runner for rollback.

## Additional diagnostic after the initial design replay

Having observed A's increased count, keep the original AW orders
and draw the same number of UP additions as A without replacement
per month. Replay 60 portfolios on continuous 2024 onward with seed
20261217. This is descriptive, with no change to rules or screening.
Also simulate A as alerts only with AW holdings and optionally the
prior confirmed TRX watches taking priority. Preserve existing clocks,
deduplicate legs, and never add notice returns to the account. This
diagnostic uses swing-refinement priced streams as an extra dependency.

## Evidence and reproduction

Run pyembed/python.exe files/audit_swing_transition.py after swing-path
and swing-refinement. Disposable local results in
.runtime/swing_transition_20261217. Data from 2017-08-17 to 2026-12-16
on the design group and 2017-11-11 to 2026-11-04 on external pairs.
554 of 593 external pairs had eligible windows. Annual models from
2021 onward. Earlier periods have no D trades and no E acceleration.

* 4,135 design trends, baseline 42/1,488 known fills, A and AC each
  54 (2,888 and 3,009 known), ABCDE 28/1,310. From 2024, A 30/1,229
  vs 23/475 base, net -15.44% vs +71.16%, drawdown 46.48% vs 24.65%.
  Combined 18/657, +14.70%, stressed -0.76%. E changed 63 of the
  original 475 exits, gained two full cycles and lost five.
* A proposal control 79 vs 79.58 expected cycles before account limits.
  Same monthly counts including AW, 3,932 proposals. After limits 3/60
  random replays reached 30 cycles, mean 23.88. This comparison is
  exploratory. Keeping A virtual alongside AW and prior quiet watches
  added 36 cycles via 2,888 extra notices. 83/3,859 resolved combined
  vs 47/979 without A. The December TRX turn did not qualify for A/B/C.
* External 10,462 trends, base 30/2,713, ABCDE 28/1,572. From 2024,
  D 23/1,332 vs base 15/1,491, net -81.19% vs -94.66%. Validation
  D had 79 proposal cycles vs 80.76 expected. Of 31 modifications,
  26 rejected and 5 unknown on design, 25 rejected and 6 unknown on
  external. No screen passed. No live changes.
