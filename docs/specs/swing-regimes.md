# Five independent strategies for multi-day trends

Registered on 2026-12-16 before the strategy replay. TH-01 through TH-12.

## Problem, objective and scope

Filtering the existing WATCH feed can never recover missed starts. Generate
fresh signals on each closed spot 4h bar. Compare each strategy independently,
their chronological union with one account and the prior either_lock control.
No live code imports the research. No changes to trading, ML or Telegram.

## Maximum history and scoring

Reuse [swing-cycle-replay](swing-cycle-replay.md) on 105 pairs from the first
available candle on 2017-08-17 through 2026-12-16 16 UTC. Verify source
overlap, split gaps and require 60 daily returns. One daily SD is the
trailing clipped standard deviation of daily log returns. The ex-post
trough, peak and reversal never enter the decisions. Count completed rises
lasting at least four days, exceeding or matching both 8% and four trough SD,
confirmed by a 2.5 SD drop. A new next-open fill must precede the instant
one third of the log gain is first achieved, within the price third as well.
The SAME ticket must exit at a profit within 24h either side of the peak
close with price at least trough plus 80% of the rise. Show early, timely
and complete unique swings, resolved tickets and unknowns separately.

## Pre-specified candidates

Each detector triggers on a false-to-true transition. Use loose / strict
settings only. Use base volume and relative bar ranges on the same symbol.

1. Recovery. Across at least 20 common names the fraction up in 24h moves
   from <50% a day earlier to ≥60%. Require a positive 24h coin return
   and break of the prior 12h closing high. Strict also requires the fraction
   above 25-day SMA to rise by ≥10 percentage points.
2. Independent rise. Coin gains in 24h and beats BTC while BTC is flat or
   down or fewer than half the market clears 25-day SMA. Higher 24h lows,
   positive fitted 48h rise ≥0.5 SD and R² ≥0.55 / 0.75.
3. Capitulation reversal. A recent 48h low is at least 2.5 / 3.5 SD below
   the preceding week's closing high. Recent volume spike ≥1.5 / 2 times
   preceding mean. A rising close recovers the 24h average with current
   volume below the spike.
4. Continuation. Above rising 25-day SMA after dipping ≥1 / 1.5 ATR from
   the previous three-day closing high within the last day. Reclaim the
   24h average from below. Strict also requires a higher daily low.
5. Range breakout. Close above previous 7-day high, log width ≤3 / 2 SD,
   previous day narrower on average than the preceding six, current volume
   ≥1 / 1.5 times previous week's mean.

Independently select each mode's entry and exit on 2017–23 only. Test three
ratcheting exits. Fast uses 2 ATR and protects 90% after max(4%, 2 SD),
standard uses 3 ATR and 90% after max(6%, 3 SD), patient uses 4 ATR and
85% after max(8%, 4 SD). Thresholds use entry SD in log space. Highest
close since entry includes the initial fill. Decisions fill next open.
Rank by harmonic mean of complete precision and recall, requiring 100
resolved tickets where possible. Break ties by early coverage then name.
Freeze for 2024–25 and 2026. These windows have been studied previously.
Do not claim pristine out-of-sample evidence.

## One account and risk

One signal stream per strategy with 24h between same-symbol starts. Suppress
new signals during that strategy's position. Combine those independent
streams without changing them on portfolio rejection. The first owner keeps
its exit. On simultaneous same-symbol signals choose the strategy with
highest training F1, then name. For scarce slots rank votes, then 48h R²,
then symbol. Include an alphabetical priority control. No queued backfills.
Exits release cash before buys. One position per pair, ten slots total,
10% equity per slot capped at available cash, 10,000 USDT starting balance,
no leverage, 15 bp per side and double-cost stress. Mark every 4h after
costs, liquidate at boundaries. Also replay 2024 through cutoff continuously
without resetting the balance or trades at New Year. Report attribution
and leave-one-out comparisons on that common period. Do not sum returns.

Use the previous 81 continuously quoted pairs on the late grid. For the
earliest period use the previous continuous BTC blocks with cash between
them and symbols continuous from first quote to block end. Report any
chained full-history account as mixed in-sample evidence with survivor
selection. Missing prices cannot create executable signals.

## Verification, acceptance and rollback

Verify causal prefixes, all five detectors, independent exits, shared cash,
duplicate conflicts and gap handling with focused tests. Require positive
net above both BTC and cash including stress in both later windows, improved
funded full-cycle counts and precision over the control, and ≥100 resolved
tickets per later window for any shortlist. Otherwise reject or report
insufficient evidence. Actual candidate replay and new forward shadow and
canary evidence remain mandatory before adoption. Rollback is to stop the
offline command. Never stage runtime data, generated reports or models.

## Allocation sensitivity after first inspection

Reversal took 995 of 1,589 actual fills in the continuous account. Keep the
original priority rule and results. As a post hoc check, limit each of the
five owners to two open positions using the same shared cash ledger. Do not
reassign duplicate signals or change the entry/exit settings. Evaluate on all
windows and keep the sensitivity result separate from promotion decisions.

## Replay evidence, 2026-12-16

Offline proxy only. The 1,264,068 closed bars on 105 pairs selected loose
entries and patient exits in all five cases on 2017–23. After correcting
the uncapped stream to keep unresolved symbols occupied until a data gap,
the rerun reproduced the frozen choices and all pre-existing account and
stress results. Every strategy and the union failed the later gates.

The continuous 2024–26 account had 1,589 starts, 1,577 resolved and 136
unique early entries. Of those, 69 exits were more than a day early, 23
more than a day late, 44 within the time window and 26 complete. The 81
eligible pairs had 1,939 completed trends vs 2,349 on the entire signal
universe. The original control completed 32. The union returned -92.30%
with 94.71% drawdown, -95.18% under stress and -87.69% without costs.
The additional two-slot cap returned -88.73% with 17 complete cycles.
Independent ledger reconstruction reproduced equity and drawdown for both
allocations across the three late windows. The mixed 2017–26 result was
-53.56% for the main union, including the selection period. Reject release.
