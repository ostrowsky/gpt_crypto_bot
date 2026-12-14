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

## EXP-03.2 / S02 frozen before execution 2026-12-14

S02-A. Rebuild S01 event membership and reconcile counts against frozen
blocks. Audit missing labels by leg. Timing requires 24h continuity even
for a 3h target. Recover only from all 36 validated local 5m bars with
positive entry and exit volume. No interpolation, no signal repair.
Record unresolved causes and original versus recovered complete blocks.

S02-B. Same calendar, phases, delay, embargo, holding time, basket and
BTC factors as S01. At every sized event draw one uniform control from
the closest ten nonleveraged non-BTC alternatives by absolute log ratio
of trailing 240-slot SD (>=160 finite, positive SD, finite current return).
Exclude pick, stable symbol index ties, seed [27011, phase, slot].
Freeze before looking at outcomes. No replacement on missing future.
Any missing leg or empty pool invalidates all six phases for that block.

S02-C. Equal 10 USDT entry nominal per event on 100 USDT reset per
block, fixed round-trip debit 22/35/44 bp of entry, single sequential
slot, no compounding. Recompute each path, reject if cash below entry
plus cost before any bet. Equal modeled turnover, no exchange sizing.
Primary paired difference against random control. Repeat S01-C nine
simultaneous tests including its support and phase rules. Report passive
basket difference separately. Journal all choices, gaps and SHA in runtime.
Already explored history, no forward access or trading changes.
Preserve Unicode symbols in the event journal using explicit UTF-8.
