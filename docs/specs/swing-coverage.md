# Entry coverage and peak retention

Protocol 2026-12-17. Offline study only. TH-01 through TH-12. No search,
parameter refitting or CLX replay. Follow the confirmed recovery rule and
cycle labels of swing-dual. All periods were seen before. No independent
holdout or claim of profit. No live changes or notifications.

## Frozen experiments

* Reference R is the confirmed recovery. X extends coverage via two
  patterns on all volatilities. Turn from a 48h closing low after a drop
  of 2.5 daily SD from the preceding week's highest close, rebound
  0.4 to 1.25 SD. Base breakout closes above the preceding 48h closes
  after a range of at most 1.5 SD over those closes. Both require a
  higher low, a close above three prior closes and no more than 1.5 SD
  from the 48h low. Trigger on transition. Test R, X and their union.
* P is the original 4 ATR patient stop, retaining 85% of the gain after
  max(8%, 4 log SD). L additionally protects 92% of the gain once the
  highest close clears max(5%, 2.5 log SD). H sells half on L and the
  rest on P. Both fills must be within one day for a full cycle. Judge
  retained amplitude and profit on unit-weighted sale price. No change
  to entry eligibility based on future results. Next open, 24h between
  starts, no re-entry through the last exit bar. No duplicate symbol.
* Reconcile the 89 timely PATIENT exits missing full success in the
  Claude study on its original signals, including overlaps and its
  60-day limit. Measure recoveries and regressions on identical entries.
  Keep this separate from main research with no 60-day stop.
* Use maximum available spot archive. Separate design pairs from external
  pairs, retain inactive symbols. Exclude leveraged, fiat, stable, gold
  and wrapped proxies in external data. Require 16 aligned quarters per
  4h bar there. Reset indicators at gaps, never carry a signal across
  missing prices. Evaluate uninterrupted history, pre-2024, 2024-25,
  2026 and 2024 onward with independent starts. Use trailing SD and ATR
  from closed bars only. A completed rise needs 4 days and 8% and 4 SD,
  confirmed by 2.5 SD reversal. Require first third before crossing in
  log price and profitable exit within 24h of top retaining 80% of rise.
  Count unique trends and unknowns. Compare same-symbol same-month random
  entries with higher close and higher low using the same exit rules.
  Random entries are a diagnostic, may overlap and share market risk.
* Simulate 10,000 USDT, 10 slots at 10% each, cash only. Prioritize R on
  ties then symbol. Charge 15 and 30 bp each side. Report net, drawdown,
  BTC, unknowns and terminal marks. No assumptions of executable exits
  after disappearance. Show lost capital stress on interrupted histories.
  For further shadow research require gains in both unique full cycles
  and precision vs R/P and above matched random precision in both late
  windows outside design, >=100 resolved per window. Money shortlist
  additionally requires improved returns vs reference, cash and BTC
  including stress, <=25% drawdown and actual forward confirmation.
  Reject failures. Stop the offline script to roll back.

## Implementation and checks

Run `pyembed\python.exe files\audit_swing_coverage.py`. It reads both
local spot stores in the adjacent Claude repository and the frozen
swing-capture archive. Results, per-signal tickets and source hashes
stay under `.runtime/swing_coverage_20261217`. Each group has a separate
account with all active pairs, without requiring continuous listing.
Mark interrupted positions at last close in the main scenario, release
the proceeds at first missing bar, and separately lose the entire
outstanding position on interruption under doubled costs. Administrative
end marks are excluded from signal grading. The ordinary mark is optimistic
and does not establish that delisted positions can be sold.

Compute random precision as expected unique successes divided by expected
resolved entries. Within one symbol and entry month sample n times with
replacement. For a leg with h hits among m eligible opens its probability
of being missed is (1-h/m)^n. Multiply misses across months for that leg.
Use all eligible opens, not just those with known outcomes. There is no
random trading account. In the missed-trend breakdown inspect only opens
in the first third, checking the SD ceiling before checking prior drop.

Reconciliation used the external Claude recovery-exits-1217 protocol
(330948c), restricting the in-memory rules dictionary to PATIENT before
loading its test. No CLX results were computed. Reproduced all published
PATIENT fields. For each of 237 early hits, evaluate the additional stop
from entry through the existing sale, taking the earlier fill. Of 89
timely misses, all were profitable, 76 sold after the peak, 13 before
and 87 were already below the retention target at the decision close.
L kept 18 of 48 successes, rescued 9 of 89 and 7 late sales, total 34.
H kept 20, rescued 7 and 0 respectively, total 27. These are overlapping
signals under the prior convention. They are not distinct portfolio fills.

## Results

4,865,171 complete bars across 593 external and 105 design symbols.
External full archive (2017-11-11 through 2026-11-04) contained 10,462
eligible rises. RP found 68 full cycles on 1,974 resolved entries and UP
754 on 49,599. The 10-slot account captured 36 and 30 respectively.
On original pairs (2017-08-17 through 2026-12-16) signal counts were 46
and 381 full cycles of 4,565 rises. These are separate universes.

External continuous 2024 onward, 6,407 eligible rises. RP detected 201
early and 36 full (36/1,088 vs 1.51% random). UP detected 3,194 early and
445 full (445/31,843 vs 0.94% random). Of 6,206 missed RP starts, 5,784
had no eligible price with low enough volatility. The 10-slot account
fell from 20 cycles on 657 fills, -25.65% to 15 on 1,506, -94.66%.
RL and RH yielded only 26 and 17 unique cycles before capacity. No
alternative cleared both late periods for precision and full counts.
Reject all eight. The reference is recovery by itself, not AW + S.
