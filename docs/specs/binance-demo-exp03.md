# EXP-03 / S01 — selection before exits, registered 2026-12-14

Offline SIMULATION on already inspected history. Freeze before calculation.
Question: does the existing Clean35 pick outperform a passive equal-weight
ETH, BNB, XRP, LTC, ADA USDT basket on the same clock? Fixed liquid proxy
with survivor bias, not the whole market. No optimizing names or phases.
Reuse EXP-02 timing panel, verified hashes, 797 series, 185 consecutive
14-day starts from 2019-11-01 UTC, six offsets 0:30:150 minutes equally
weighted. Preserve frozen Clean35 mask including warmup and terminal embargo.
Exclude BTC picks. Enter 30 minutes after decision, hold 3h open to close
(timing r at decision index +7 half hours). No overlapping bets within
phase. Omit last slot of every block to keep outcomes inside it.

S01-A: size both sides to smaller trailing volatility (last 240 three-hour
observations through decision, >=160 paired finite, positive SD), no leverage.
No signal or insufficient past means cash. Missing future on either leg or BTC
invalidates whole paired block across phases. Never drop losers selectively.
S01-B: reset 100 USDT each block, compound each leg independently, invest
its risk fraction of current equity including entry fee budget. Liquidate
each event, charge half round-trip rate on each actual side at 22,35,44 bp,
recompute every balance. Fractional friction model, no order filters or depth.
Save paired block paths, counts, raw equal-notional spread and SHA provenance.
S01-C: primary mean paired net USDT per block and intercept of paired
net regressed on contemporaneous unscaled basket and BTC sums on signal
windows (market adjustment conditional on entries). Circular moving-block
bootstrap on original 185 dates, length 4, 19999 draws seed 27011.
Bonferroni simultaneous two-sided 95% family for 3 costs x (spread,
intercept, pick net). Require all nine lower bounds positive, >=150
complete blocks and positive paired means in every phase at every cost.
Missing rank/support => UNKNOWN. Phase breakdown descriptive only.
S01-D: reserve 2026-12-15 through 2027-06-01 UTC exclusive (12 blocks)
for unchanged prospective replication only. Require timestamped pre-outcome
signals, no backfill. No reading forward data here. No promotion, service
or account changes even on positive history. Prior exploration uncorrected.

Post-run diagnostic clarification: below 150 complete blocks retain UNKNOWN
and report intervals as descriptive only. Enforce the existing final 16-slot
embargo in the simulator too. The archive excludes its right endpoint.
