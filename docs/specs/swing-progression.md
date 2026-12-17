# Confirmed swing exit progression

Offline protocol frozen 2026-12-17 before new exit comparisons.
TH-01 through TH-12. No changes to live trades, CLX, Telegram or orders.
Run pyembed/python.exe files/audit_swing_progression.py after swing-capacity.
Stop this runner for rollback. New data and actual-candidate shadow
verification with risk guards are mandatory before deployment.

## Anchor and loss diagnosis

Keep swing-lifecycle WATCH, 12h BUY confirmation, repriced next-open
entry and the independent notification clock from swing-capacity.
All 659 eligible pairs, 105 longer archives and 554 others, including
inactive names. Preserve every false entry and original UP cooldown.
No changes to selection, ranking or allocation. Track the same BUYs
as independent observations, then separately replay the shared book.
One strict cycle per symbol and peak. Growth at least 4 days, 8% and
4 daily log SD, reversal 2.5 SD. Enter by first crossing of one third
log gain, price in that band. Same-position profitable sale within
24h of closing peak retaining 80% of movement from bottom. Unknown
labels or missing executions excluded, never counted as a miss.

Prior diagnostic on original confirmed trades. Of 1,886 premature
exits, 1,231 used the armed 85% lock, 402 were profitable ATR triggers
and 253 nonprofitable ATR triggers at decision close. All 586 strict
successes used the lock. Among the premature locked sales 1,023
regained the prior high within 72h. This conditional hindsight rate
is not the population rate. Protect successful exits, change only
specific failure mechanisms. No broad weakening or new parameter grid.

## Fixed sequence

Start at P0 (original patient stop). At every step change only the
last retained signal rule. If it fails, continue from its parent.
All decisions use closed bars. Sell on the following open. Delays
are one-shot. Never extend an original losing trigger.

1. P1. Deep overshoot of the 85% lock. If positive but retaining
   less than 75% of peak profit at the trigger close, wait up to
   72h for a rebound to 90% retention. Exit on that recovery, a
   further 1 entry SD decline, breakeven, or timeout.
2. P2. On other positive locked stops predict recovery of the prior
   closing high over 72h. At probability >=60% wait for recovery,
   same downside guard and timeout. If recovered resume the original
   4 ATR and 85% lock from the new high. Never repeat the deferral.
3. P3. For profitable unarmed ATR exits delay until a completed UTC
   12h block closes below the preceding 24h low of closes. Keep the
   downside guard on every 4h bar. Resume the original rules at
   activation of the profit lock. No extension after activation.
4. P4. Above activation and holding >=90% of peak profit, compare
   two forecasts, next-open strict cycle probability and new high
   within 72h. At top training decile of strict probability and
   <=50% chance of recovering or surpassing the peak, take profit.
   Only inspect bars before original trigger, so deferrals are
   unaffected after it. Do not extend stops with these forecasts.
5. P5. Separate re-entry diagnostic after the retained exit. Within
   72h of selling a profitable position, buy once after closing above
   the prior closing peak with higher low. Exit by original patient
   rule. Do not give the first trade credit for a second entry.
   Measure extra trades and funded performance separately. No promotion
   to strict-cycle policy.

P2 learns on all positive locked triggers. P4 learns on eligible
pre-trigger bars. Include negative cases. Features from closed prices,
age, pullback, volatility, ATR, momentum, efficiency and volume.
Annual expanding L2 logistic with minimum 300 cases and 10 per class,
freeze at January 2024. Observe all 18 future bars for recovery labels.
For strict targets require known swing reset and sale before cutoff.
Absent models preserve the parent. Use swing-capacity archive hashes.

## Promotion and checks

Require more strict cycles and higher precision on identical proposal
streams in BOTH validation 2024-25 and 2026, plus more full-history
cycles. Require positive cycle difference among jointly resolved
entries in both late windows and >=100 resolved per window. Keep
pre-2024 and continuous 2024 onward results separate. Document gained
and lost legs, unresolved changes, exit timing and concentration.
All periods are reused. This progression is exploratory. Distinguish
a retained research step from independent confirmation.

One 10,000 USDT cash account, ten slots at 10%, 15 bp each way and
30 bp stress, plus write-off sensitivity at interrupted histories.
Reprice every sale and recompute capacity, no overlap per symbol in
the account. Require improved funded count and precision, positive
net above reference and BTC including stress, drawdown <=25% in both
late windows for an economic screen. Never fund virtual alerts.

## Follow-up fixed after P1 through P5, before P6

P1 plus P3 increased strict signals to 677 but late exits to 663
from 435. P6 changes one parameter derived from the objective.
On the initial P1 overshoot only, take the first recovery to 80%
of the gain from buy instead of waiting for 90%. Same 72h timeout,
same downside guard, same P3. The true bottom is unknown at exit.
Require the same promotion gates versus P3 plus fewer late legs
over full history. No further threshold search. Then transfer only
the retained rules unchanged to immediate UP buys as a robustness
diagnostic. The signals overlap with confirmation. This is not
independent evidence and cannot change the selection.

## Frozen research checkpoint

Maximum joint history 2017-08-17 to 2026-12-16, shorter group through
Nov 4. 24,684 confirmed BUYs and 15,027 completed trends. P0 had
586/24,246, P1 663/24,245. Reject P2 (210 vs 248 validation and 113
vs 135 test). Retain P3 (677/24,244). P4 had 691 but failed 2026
with 136 vs 138. P5 on P3 added 169 portfolio re-entries. Its first
trades alone scored 80 full cycles.
No re-entry gets cycle credit. It did not pass the economic objective.

Retain P6 for signal research only. Results are 701/24,244 full,
414/15,078 continuous, 264/10,109 validation and 146/4,935 test.
Gained 126 cycles and lost 11 versus original, including 103 gains
from timely exits with previously inadequate price. Late exits rose
from 435 to 619, premature exits fell from 1,886 to 1,817. In 87
peak months with early legs 48 improved and two regressed. The month
resampling range for the change is descriptive, not corrected for
model selection. Unchanged transfer to immediate UP yielded 1,410
vs 1,135. The shared account deteriorated from -66.52% to -84.14%
on confirmed signals. No economic promotion.

Use checkpoint.json under .runtime/swing_progression_20261217 as
the next paired research reference. Preserve the 12h confirmed BUY
timestamps and separately report known outcomes, early and late
misses, and changes to slot occupancy relative to P6 and P0. The
immediate clock is an overlapping diagnostic, never add its counts
to the confirmed clock. No notification or production changes.
