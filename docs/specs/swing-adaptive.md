# P6 development with adaptive portfolio size

Offline protocol fixed 2026-12-17. TH-01 through TH-12. Use the
frozen P6 checkpoint, all 659 pairs and UP WATCH to 12h BUY clocks.
All windows have been inspected before. No orders or notifications.
Run pyembed/python.exe files/audit_swing_adaptive.py after
swing-progression. Stop this runner for rollback. No live use without
forward confirmation on actual candidates, limits and a rollback switch.

## Single changes and complete matrix

Of the 1,817 known early sales, 1,187 used the original sale, 357
involved the 12h extension and 273 a rebound. The 12h branch also
had 377 late legs. Keep the confirmed BUY, P6 and its prior cooldown.
A and C address premature profitable sales. B and D protect prior
gains. E selects at the confirmed BUY using previous P6 successes.
Use every subset. No parameter search.

* A. First correction. At a profitable P6 trigger with a peak gain
  >=2 entry log SD look for the first correction in an intact climb.
  No earlier recovery to a high after a 1 SD pullback during this
  trade, latest 24h low above previous 24h low. Allow one extension.
* B. Maturity. Locate the lowest closing price in the seven days
  ending before the buy. After four days from that low and rise
  >=8% and >=4 low-date SD, protect 85% of this observed advance
  if peak is above buy. Exit on a close below the protection while
  still profitable. This low is causal, never the future graded low.
* C. Remaining potential vs risk. At a profitable P6 trigger with
  peak gain >=2 SD estimate the next 72h maximum upside and adverse
  excursion of closes relative to the last close in entry SD (cap
  at six SD). Standardized ridge with fixed penalty 100. Allow one
  extension if predicted upside exceeds downside by 25% or more.
  With A require both to agree. Missing prediction means no delay.
* D. After the first new closing high above an already armed P6
  peak (8% and 4 SD above buy), trail at the tighter of 90% retained
  gain and one current ATR below the running peak. Do not loosen.
* E. Estimate strict full-cycle probability on the original P6 BUY
  and exit, with trailing volatility, ATR, momentum, volume, recovery
  source, candle position, efficiency and strength per swing-capacity.
  Require top training quartile, score priority then original order.
  Require both observed exit and known swing reset before fitting.
  Skip before first fit. No E learning from modified exits.

A/C wait at most 18 four-hour bars for recovery of the previous
peak. Exit first at breakeven or a further 1 SD decline. At recovery
resume P6 profit protection without a second grace period. B/D may
only shorten planned exits, including during extensions. Decisions
use closed candles, execution next open. Train annually with expanding
prior years, 300 complete samples minimum, freeze January 2024. Report
late errors vs historical prior, and exact expected unique cycles for
equal monthly draws without replacement with identical exits.

## Capacity and evaluation

Each subset runs with fixed 10 slots and elastic 10 to 40 slots.
Additional fixed 40-slot control separates adaptation from scaling.
At each opening after exits, count distinct currently active independent
selected signals including simultaneous candidates (demand N). Use
ceil(sqrt(10*N)), clipped to [10,40]. No signal survives its exit.
Use only current demand, no future demand. Buy up to 1/limit of equity,
constrained by cash. On contraction grandfather existing trades until
their own stops. No partial sales to free cash, leverage or duplicates.
Same starting 10,000 USDT, fees plus slippage 15 bp each side, stress
30 bp, additional stress writes off interrupted positions. Mark breaks
at last close otherwise. Record slots, interrupted trades, blocking,
fees and first-order timing separately from portfolio returns.

Same strict P6 goal. >=4 days, >=8% and 4 SD rise, 2.5 SD reversal.
Entry by first third crossing and within that third of log gain by
price. Same-position profitable exit +/-24h of closing peak retaining
80% of amplitude from bottom. Unique symbol/peak. Unknown labels or
absent executable exits excluded from timing. Five prior windows with
independent cash. Reconcile all unmodified fixed-10 baselines.

For sequential research compare A through E in order to the last
retained signal rule. Retain only higher unique cycles and precision
in 2024-25 AND 2026 separately and more cycles on maximum history.
Minimum 100 resolved and E must beat random precision in each late
window. Report all other subsets as exploratory, not a second attempt.
Check funded timing vs matching P6 under each capacity policy and
adaptive vs fixed 10 for each rule. For economics require funded
timing, positive net above BTC and reference in both late windows even
under stress and write-offs, drawdown <=25%. No automatic promotion.

## Exploratory cash control, registered after the three main runs

The full P6 adaptive account refused 15,512 orders for lack of cash.
Keep its adaptive admission cap but size each new order for 40 slots
from the start, leaving spare cash at low demand. Repeat the entire
matrix. Compare against adaptive and fixed 40. This is a diagnostic
on previously viewed data and cannot change the sequential decision.

After screening, A+D alone improved funded count and precision in
both late periods for all three expanded accounts. Attribute its delta
by first regrading the exact P6 purchases with A+D exits, then comparing
with the actually funded A+D purchases. The intermediate set may not
be fundable. Use it for timing attribution only, never for return.

## Observations and decision, 2026-12-17

2017-08-17 04:00 through 2026-12-16 20:00 exclusive UTC. 659 pairs
in aggregate, with gaps, shorter histories and differing end dates
(554 end by Nov 4). 647 had at least one confirmed purchase signal.
15,027 completed trends. Reconciled every P6 fixed-10 ledger with
the prior run. The five windows overlap and cannot be summed.
All 32 subsets x 4 policies x 5 windows x 3 cost cases were run.
Artifacts remain local in .runtime/swing_adaptive_20261217. Run
audit_swing_adaptive.py to regenerate JSON, ledgers and CSV files.

| Rule | Full cycles / known signals | 2024-25 cycles | 2026 cycles | Funded cycles with reserve |
| --- | --- | --- | --- | --- |
| P6 | 701 / 24244 | 264 | 146 | 210 |
| A | 643 / 24243 | 256 | 120 | 195 |
| B | 424 / 24258 | 176 | 98 | 147 |
| C | 601 / 24240 | 221 | 121 | 172 |
| D | 691 / 24245 | 262 | 147 | 217 |
| E | 209 / 6081 | 96 | 56 | 98 |
| ABCDE | 148 / 6085 | 70 | 40 | 75 |
| AD | 683 / 24244 | 267 | 145 | 219 |

Reject A through E sequentially. None of the 31 additions passed the
signal gate. E beats monthly random selection in both late periods
(3.61% vs 2.75%, 3.27% vs 2.70%) but costs too many cycles.
Brier after 2023 is 0.026939 vs prior 0.026933. C improves excursion
MSE (up 2.073 vs 2.198, down 1.649 vs 1.901) but weakens timing.

| P6 account | Mean slots | Buys | Early | Cycles | Net | Peak drawdown | Doubled costs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 6.52 | 3218 | 429 | 77 | -84.14% | 98.67% | -93.83% |
| Adaptive | 13.60 | 6736 | 922 | 173 | -67.95% | 97.15% | -87.16% |
| 40 | 20.66 | 10091 | 1420 | 256 | -73.82% | 93.20% | -87.62% |
| Adaptive reserve | 16.67 | 8187 | 1179 | 210 | -29.75% | 84.83% | -61.83% |

P0 occupied 6.47 slots on average. Reserve cuts cash refusals from
15,512 to 194 but capacity refusals rise from 2,274 to 16,115.
Relative to ten slots it adds 134 full cycles and loses one.
Brutal interruption stress costs 99.41% in that account. Fractional
sizing ignores exchange minimum order sizes and market impact.
At the Dec 6 TRX BUY (16:00 UTC) 28 signals imply 17 slots. Ten
fixed and reserve were full. Adaptive had 14 positions but no cash.
Fixed 40 bought with 24 positions already held. Exit remains unknown.

AD raised funded timing versus P6 in both late windows across the
three expanded accounts. With reserve, 69 to 71 and 43 to 44.
Full history P6 reserve 210 to 223 with identical buys, then 219
after capacity. The +9 represents 57 gained and 48 lost. Month
resampling range -14 to +33, descriptive only. AD reserve net
-27.78%, drawdown 84.56%. With fixed 40 it reached 264 cycles.
Keep this interaction exploratory. The signal stream lost 18 cycles.

No economic pass. Best full net across the search was CDE with ten
slots (+0.55%, stressed -40.27%, drawdown 69.56%, BTC +924.47%).
All 128 accounts lost in continuous 2024 onward and separately in
2026. Retain P6 as research reference only. No production changes.
