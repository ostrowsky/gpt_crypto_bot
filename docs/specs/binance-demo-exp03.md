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

## EXP-03.3 / S03 registered 2026-12-14 before outcome extraction

S03-A. Freeze S02 journal SHA 79abdc4ec11e0b1780e787d29bf323efa73e51294f9621befaee1ab90a062d2b.
Use only phase, slot and two symbols from its 20296 decisions. All 185 starts,
6 phases, 30m delay, horizons 1/3/6/12/24/48/72 hours. One slot per phase
reset each block. Accept earliest eligible decision when flat, including
decision exactly at previous exit. Require exit within block. Freeze this
schedule before reading labels, never replace missing outcomes.

S03-B. Compare unfiltered with paired liquid subset. At decision both
symbols must have 12 consecutive completed 5m candles, every quote volume
>=1000 USDT (10 USDT <=1% of each bar), trailing hour >=60000 USDT.
Report marginal pick and control acceptance and joint count. Proxy for
activity only. No future volume in filter. Joint subset is research only.

S03-C. Verify local archive hashes. For each leg require continuous validated
5m series for holding window and positive first/last quote volume. Use open
to final close. Any gap on pick, control, BTC or S01 basket invalidates
the whole six-phase block. Report missing, scheduled, complete and traded
counts. S02 fixed nominal economics and three cost replays. Compare to
concurrent basket on identical tickets. Diagnostic unlevered equal nominal,
not equal volatility. Control volatility matching inherited from S02.

S03-D. Repeat S02 paired, adjusted and absolute tests on equal-phase block
means with common S01 moving-block draws and Bonferroni across 126 endpoints
(7 horizons x 2 subsets x 3 costs x 3 metrics). Require >=150 complete
blocks, valid regression, all nine lower bounds positive and positive
paired net in each phase per configuration. Empty blocks are cash.
Singular or insufficient => UNKNOWN. Diagnostic intervals allowed.
Keep event arrays, eligibility, selected windows, block results, hashes
and counts locally. Historical simulation only. S01 forward remains sealed.

## EXP-03.4 / S04 frozen 2026-12-14 before calculation

A. Inherit all S03 events and settings, both liquidity arms, same 185
starts, six schedules, H=1/3/6/12/24/48/72h and 22/35/44 bp. Pin S03
arrays 2913ba60a906a3b0fa3d6c605dd87ef2e940130c467fe4b0cb495bb97d26d7e6
and Clean35 ensemble scores 836134c05d6e27e9aaa9fbe5bffbf70997856ddeac271399bf0d0ef694df0591.
Use original score, not realized return. For each phase separately take
last 100 earlier valid S02 signals before liquidity filtering. Exclude
untrained sentinel 1 from ranks and history. Top 1/5/10/20/50% requires
score strictly above the kth highest prior value, cash during warmup.
All = exact S03 reference including warmup. Groups nested, actual shares
may vary. Apply eligibility before scheduling. No future thresholds.

B. Retain S03 complete-case, market adjustment and absolute profit gates.
Require >=150 complete blocks, >=100 used tickets and each phase represented.
19,999 original-axis circular draws, length 4, seed 27011. Two-sided 95%
Bonferroni across 756 financial endpoints (84 x 9). Rare tail estimates
are coarse. No ranking on unseen data. Report coverage, six phase means,
paired control, basket and cash results. Compare groups descriptively
since sample composition and ticket count change. No promotion.

C. Descriptive first passage for picks on used tickets. Reopen only S03
hash-verified 5m archives. From delayed open through horizon inclusive
of last candle, compare high/low against symmetric 1/2/3/5% barriers.
Count up first, down first, same first bar ambiguous and neither separately.
Denominator all used tickets, never resolve ties optimistically. Gross
path statistics only, no exit strategy, no inference or selection by hits.
Reconcile used paths to S03 endpoint returns. Save arrays, masks, counts
and SHA in runtime. No forward reads, private endpoints or order changes.
