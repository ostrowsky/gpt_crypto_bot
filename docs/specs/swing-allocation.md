# P6 allocation, corrections and independent alerts

2026-12-17 research protocol. TH-01 through TH-12. Run
pyembed/python.exe files/audit_swing_allocation.py after swing-adaptive.
No production, order or Telegram path. Stop the runner for rollback.
Forward validation on actual candidates and separate guarded rollout
are required for live use. All available windows already inspected.

## Frozen comparison

Use the P6 adaptive reserve reference with identical 12h confirmed
purchases, cooloffs, P6 exits, four-hour candles, volume, gaps and
labels from swing-adaptive. Check archived hashes, 659 pairs, 24,684
full-history signals and exact baseline fills. Use maximum joint
history and independent pre-2024, 2024-25, 2026 and continuous 2024+
accounts. Preserve 10,000 USDT, 15 bp each side, 30 bp stress and
additional write-off of interrupted positions. Close a truncated
account at last close, exclude incomplete labels from timing.
Fractional sizes, no leverage, no exchange minima or impact.
No future price or eventual outcome available to allocation.

A. Use the prior E probability to sort simultaneous BUYs, no veto.
Same entry features, labels available only after sale and swing
resolution, annual prior fits frozen at Jan 2024. Ties and missing
forecasts use original order. Check against P6 and shuffled orders
within each open, fixed seeds 0 through 19, actual account replay.

B. Allow extra slots for simultaneous demand and mature winners.
Start from the old limit ceil(sqrt(10*N)) bounded to 10..40, N live
distinct independent names including new arrivals. Add one slot
for each new distinct eligible candidate beyond the first and one
for each held position that previously reached the P6 profit lock.
Keep the ceiling of 40 units and grandfather excess on contraction.
Cap each new order at 2.5% of starting bar equity and divide free
cash evenly over at least the number of currently available units.
Use exits first. Never borrow.

C. On first P6 lock activation (close >=8% and >=4 entry SD above
BUY) sell half next open if final exit has not fired. Half a slot
continues to count until final sale. Never admit a full position
with less than one unit available. Report full closes and weighted
sales separately. Strict success requires the original profitable
near-peak final exit AND combined proceeds passing the same price
floor and profitability check. Never count a partial as another hit.
Also check both sales in the +/-24h interval for sensitivity.

D. Develop the prior first-correction plus new-high trail (old AD).
Keep the prior D tightening and restrict A's single grace period to
young, intact advances. No lock yet and last close above trailing
24h mean at P6 exit in addition to the old A criteria. Compare both
to P6 and old AD. Attribute paired changes at the same buys and after
allocation. Record which types of corrections benefit.

E. Shadow each candidate through its own exit regardless of funds.
Without E expose only funded entries. With E count all alerts, with
a separate ledger for unfunded signals. No portfolio effect or
credit for a missed BUY in funded returns. No duplicate peak credit.
Share execution for E twins and retain both in all tables.

## Decision

Use all 32 subsets. Strict cycle from swing-adaptive (>=4 days,
>=8% and 4 SD rise, 2.5 SD reversal, first third by log price and
crossing, profitable final exit +/-24h holding >=80% of rise).
For A through D compare to the last retained funded rule. Require
more unique cycles on full history, higher count and precision in
both late windows with >=100 known trades. For A also beat median
shuffled precision in each late window. E is evaluated separately
for incremental coverage and identical cash. Report other subsets
as exploratory. Economic pass additionally requires drawdown <=25%
and net, stress and write-off returns above zero, BTC and P6 reserve
in each late window. Record unknowns, blocking, fees, occupancy,
cases and discriminating controls. No automatic promotion.

## Exploratory timing diagnostic

The D continuation gate never fired. Among 1,371 P6 first corrections
1,283 were already armed, 88 failed the trailing mean check. Preserve
the negative result. Test one earlier reading of the mean in these
88 young cases. At the first down close after the running peak that
still stands at the P6 trigger, record whether price remains above
its trailing day mean. The actual decision stays at the P6 trigger,
using only historical closes. Keep the same single extension and
tightening. Record return to the peak over the next 72h separately
from strict cycles, excluding incomplete horizons. Replay on all
windows with reserve and compare to D. No change to selection.

## Exploratory partial sale repair

Of 209 funded cycles credited by final sale alone in C, only 139
met the weighted floor. Change just the split clock. Wait for the
existing tight trail on a new high (previous study D) to trigger,
then sell half if P6 did not yet sell. Keep the P6 terminal sale,
same strict weighted grading, no discretionary second split. Replay
all windows against C and P6 under the original reserve. Do not use
this diagnostic to replace a failed member of the primary matrix.

## Evidence and decision

Joint history 2017-08-17 04:00 to 2026-12-16 20:00 exclusive UTC.
659 pairs, uneven histories and gaps, 554 series ending by Nov 4.
647 pairs had 24,684 confirmed purchases proposed. 15,027 completed
trends. Each window starts from cash. Windows overlap, do not sum.
All candidate and outcome data were previously inspected. Results
are diagnostic only. Files in .runtime/swing_allocation_20261217
include matrix.csv (160 rows), pairs.csv, per-window ledgers and
verdict.json. All E twins reconciled in all five windows.

| Variant | Full cycles / resolved fills | 2024-25 | 2026 | Full net | Full drawdown |
| --- | --- | --- | --- | --- | --- |
| P6 reserve | 210 / 7986 | 69 | 43 | -29.75% | 84.83% |
| A | 220 / 8057 | 71 | 47 | -39.92% | 85.13% |
| B | 241 / 8979 | 82 | 41 | -56.14% | 91.29% |
| C | 139 / 8064 | 42 | 31 | -16.15% | 83.81% |
| D | 217 / 8009 | 67 | 46 | -28.22% | 84.34% |
| E | 210 / 7986 | 69 | 43 | -29.75% | 84.83% |
| ABCDE | 189 / 9170 | 54 | 40 | -31.31% | 91.09% |
| BD | 244 / 9013 | 81 | 45 | -54.01% | 90.97% |

A gained 107 and lost 97 cycles. Month resampling range -14 to
+36, unadjusted. 13/20 random queues equalled or beat A precision
in 2024-25, 2/20 in 2026. Reject A pending independent evidence.
B and D fail different late windows. BD added 8 cycles at identical
buys and 26 from the changed mix but 45/1664 in 2026 falls below
43/1507 in precision. C made 1669 splits. Its 209 terminal hits
become 139 with the price floor and 113 with both sales near peak.
The deferred diagnostic restores 193/7997, both sales near peak 183,
net -30.54%. Reject both ways of splitting.

D had no qualifying intact corrections. Its entire effect was tighter
trailing. The earlier reading recovers the high in 10/67 above-mean
cases and 5/20 below. One unresolved. Zero incremental independent
cycles. Do not interpret the extra two funded cycles as exit gains.

E provides 701/24244 visible cycles vs 210/7986 funded, a 491-cycle
coverage difference with no portfolio benefit. E with ABCD exposes
527/24245 vs 189/9170 funded. At 2026-12-06 16:00 UTC, P6 skipped
TRX at 17/17, A bought at 14/17 and B at 24/27. The outcome remains
unknown. No real alerts were sent.

All 16 distinct capital policies lost over full history and continuous
2024 onward (BTC +924.47% and +3.25%). Even the highest historical
net, CD at -12.19%, fell to -52.70% with doubled costs. No timing
or economic pass. Preserve P6 reserve as a comparison, track alerts
separately, no production use.
