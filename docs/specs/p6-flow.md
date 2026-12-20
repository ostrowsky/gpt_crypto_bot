# P6, B and D flow confirmation

2026-12-20. Offline research only, TH-01 through TH-12. Stop runner
for rollback. No orders, notifications or production changes. A
deployment would require fresh forward shadow data, approval, separate
guardrails, rollback and canary. No independent test period remains.

## Protocol before results

Reuse p6-external's frozen 659-pair raw and D ledgers, all watches,
including inactive series from 2017-08-17 through 2026-12-16 UTC.
No position or capital cap. Keep simple crest exits, 15 bp per side,
first-third labels and maturity censoring unchanged. A cycle is a
distinct early peak with a sale within 24h of it retaining >=80% of
its growth. Compare P6 and B separately and pooled for both clocks.
Entry on open after closed observations. Public archive timestamps
approximate availability. No interpolation across gaps or backfills
from future data. Missing evidence never counts as a negative vote.

Freeze the following rules with no parameter search. Use taker buy
quote divided by total quote across closed 4h bars. OI change runs
from the start of the last closed bar to ten minutes before entry.

* P, persistence. Spot share above 50% and above this pair's own
  previous 30-day aggregate (ending 72h ago) on at least three of
  the four horizons 12/24/48/72 hours, including 12h.
* M, mechanism. Distinguish price rising on falling OI (possible
  covering) from rising on growing OI (new contracts). Support the
  former when last-bar spot share exceeds half, the latter when
  it exceeds half and also the previous 12h share. Report both
  rising-price branches separately including their unfiltered sets.
  A change in contracts cannot identify who opened a trade.
* L, spot lead. Compare the first move above half in taker share
  over the last 12h on spot and matching USD-M perpetual. Require
  both at or below half in the preceding bar, spot first, spot
  still above half. Perpetual can remain below half. No inference
  of intrabar precedence or actual future convergence.
* A, absorption. In the last 12h sellers initiated more than half
  the spot quote turnover. Price closed at or above the 12h open,
  the low rose relative to the preceding 12h. Diagnostic proxy.
* T, adaptive timing. At each eligible decision require spot share
  above half and increasing versus the preceding bar, or rising
  price with declining OI and share above half. On failure wait
  for the next eligible decision at +4/8/12/24h. Raw accepts any
  valid slot, D retains its original rank and B delay constraints.
  Missing T inputs preserve that slot's original eligibility.
  Stop at the first acceptance. Track deferred, skipped and
  unknown-fallback entries separately. No retrospective best price.

For all 32 subsets including the empty set, T changes the clock,
then the remaining selected rules mark priority by strict majority
on complete rows at that actual time. Report unanimous opposition
as a separate veto, retaining missing data. With only T evaluate
all resulting entries. Compare at equal coverage within each clock
against expected random selection by original watch month, subtype
and actual lag. Also match the exact purchase bar. Distinguish
singleton strata. Report paired differences versus original raw or
D including the cost of skipped watches. Compare T with a random
schedule preserving counts by watch month and subtype and feasible
slot pattern, drawing from all eligible watches for that slot.

Include full, before 2024, 2024-25, 2026 and continuous 2024+.
Use 5000 paired monthly resamples. Require in both late windows
>=100 sales, positive lower 95% bounds on early precision and net
vs matched control, no worse non-early net vs eligible, and higher
precision and net than unmodified baseline. For adoption as a
filter additionally require retention of >=95% of each original
peak set (early, >=30%, >=60%, full cycles). Check veto separately
against the unchanged baseline with the same retention and paired
positive lower bounds, no worse non-early net. Low support or
undefined comparisons are UNKNOWN. All intervals are nominal,
overlapping watches and repeated research limit inference.

Run pyembed/python.exe -B files/fetch_p6_flow.py followed by
files/audit_p6_flow.py using the p6-external workspace archives.
All generated data stay in .runtime/p6_flow_20261220.

## Attribution fixed while downloads were pending

Compare delayed T entries to the exact same watches at the original
price, separately from skips, unchanged and missing-data fallbacks.
Use only shared mature labels for paired precision and paired sales
for net. Report paired changes and intervals by watch month. Show
how much of the T result comes from unobserved inputs. The matched
lag permutation conditions on the observed schedule, including later
eligibility. It is a retrospective diagnostic and cannot select
entries live. For T plus votes the random comparison measures only
the incremental votes given T. Use differences against the original
clock to measure the end-to-end outcome. C/F are declining/growing
OI on a positive candle, C+/F+ apply M inside those branches.

P and A have mutually exclusive 12-hour volume requirements.
Alongside the frozen majority rule, report how often each subset
is selected on exactly the same complete PMLA support for each clock
and count exact vote patterns. This checks whether contributions
are masked by incompatible votes or by gaps in derivative coverage.
It does not redefine the selection gate.

## Replay evidence, 2026-12-20

The archive spans 4,865,171 candles on 659 pairs including inactive
ones. 658 produced raw watches. Individual histories end at different
times. All 39,167 additional downloads succeeded (1,377 spot ZIPs,
15,784 USD-M klines and 22,006 daily metrics). Source hashes are in
previous.json and current.json, mapping and upstream hashes in
inputs.json. SHA256 for flow.npy in this run is
e2512085f5ac062b542307c10475b31d2d90416a6e0bc9c85969ee5c6a195a4c.
Out of 397,391 feasible observations P had 392,381 valid, M 262,450,
L 274,414, A 397,374 and T 262,453. P and A first appear in 2017,
L in January 2020, M and T in September 2020. Perpetual evidence
covers 473 pairs. Both OI directions match the prior archive on
79,540 raw watches and 42,939 D entries. All baseline counts, means
and peak metrics were reproduced. Coverage differs from eligibility.

Precision and net below are percentages. Controls are matched expected
values for the preceding column. T includes missing-data fallbacks.
Eligible is measured at the selected clock. Full denotes the entire
frozen history, continuous denotes 2024 onward.

Union raw full

| Rule | Eligible | Selected | Early / mature | Precision | Control | Sales | Net | Control | Peaks | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 79540 | 79540 | 10270 / 78714 | 13.05 | - | 78583 | -0.59 | - | 8058 | 2368 |
| P | 78536 | 17273 | 2332 / 17056 | 13.67 | 13.23 | 17051 | -0.30 | -0.52 | 2083 | 589 |
| M | 52538 | 24209 | 3087 / 24115 | 12.80 | 12.41 | 24044 | -1.04 | -1.17 | 2840 | 769 |
| L | 54923 | 4814 | 577 / 4786 | 12.06 | 12.57 | 4773 | -1.35 | -0.99 | 575 | 148 |
| A | 79537 | 21878 | 2902 / 21640 | 13.41 | 13.93 | 21601 | -0.58 | -0.35 | 2655 | 755 |
| T | 74857 | 74857 | 9736 / 74051 | 13.15 | 12.88 | 73933 | -0.54 | -0.55 | 7694 | 2261 |
| PMLA | 52102 | 1373 | 184 / 1370 | 13.43 | 12.64 | 1366 | -1.06 | -1.06 | 184 | 43 |
| PMLAT | 47396 | 1995 | 272 / 1989 | 13.68 | 13.42 | 1982 | -1.12 | -0.78 | 258 | 65 |

Union D full

| Rule | Eligible | Selected | Early / mature | Precision | Control | Sales | Net | Control | Peaks | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 42939 | 42939 | 8217 / 42370 | 19.39 | - | 42387 | -0.15 | - | 6579 | 1897 |
| P | 42485 | 10594 | 2097 / 10441 | 20.08 | 19.60 | 10452 | -0.02 | -0.11 | 1858 | 510 |
| M | 29131 | 12215 | 2406 / 12146 | 19.81 | 19.37 | 12128 | -0.44 | -0.52 | 2197 | 601 |
| L | 30097 | 1925 | 342 / 1907 | 17.93 | 19.77 | 1905 | -1.08 | -0.26 | 334 | 81 |
| A | 42939 | 16142 | 3100 / 15920 | 19.47 | 19.50 | 15935 | -0.26 | -0.16 | 2751 | 745 |
| T | 33881 | 33881 | 6583 / 33364 | 19.73 | 19.63 | 33399 | -0.07 | -0.08 | 5402 | 1556 |
| PMLA | 28916 | 682 | 123 / 680 | 18.09 | 19.45 | 677 | -1.19 | -0.37 | 120 | 29 |
| PMLAT | 19922 | 854 | 156 / 849 | 18.37 | 19.76 | 846 | -1.37 | -0.61 | 149 | 38 |

Union raw continuous

| Rule | Eligible | Selected | Early / mature | Precision | Control | Sales | Net | Control | Peaks | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 48467 | 48467 | 5873 / 48291 | 12.16 | - | 48064 | -1.34 | - | 4584 | 1319 |
| P | 48467 | 11512 | 1450 / 11455 | 12.66 | 12.25 | 11408 | -1.00 | -1.30 | 1273 | 374 |
| M | 39067 | 18005 | 2204 / 17947 | 12.28 | 11.92 | 17885 | -1.27 | -1.42 | 2019 | 552 |
| L | 39078 | 3166 | 361 / 3160 | 11.42 | 11.83 | 3149 | -1.38 | -1.35 | 360 | 99 |
| A | 48467 | 12788 | 1570 / 12748 | 12.32 | 13.03 | 12691 | -1.56 | -1.18 | 1444 | 386 |
| T | 45154 | 45154 | 5515 / 44989 | 12.26 | 11.97 | 44771 | -1.29 | -1.30 | 4341 | 1258 |
| PMLA | 39060 | 1006 | 131 / 1004 | 13.05 | 11.88 | 1000 | -1.15 | -1.32 | 131 | 34 |
| PMLAT | 35736 | 1443 | 191 / 1438 | 13.28 | 12.90 | 1432 | -1.36 | -0.94 | 180 | 51 |

Union D continuous

| Rule | Eligible | Selected | Early / mature | Precision | Control | Sales | Net | Control | Peaks | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 27695 | 27695 | 5108 / 27574 | 18.52 | - | 27512 | -0.90 | - | 4065 | 1145 |
| P | 27695 | 7338 | 1392 / 7299 | 19.07 | 18.72 | 7280 | -0.69 | -0.81 | 1224 | 338 |
| M | 22272 | 9297 | 1806 / 9253 | 19.52 | 19.01 | 9237 | -0.82 | -0.85 | 1642 | 444 |
| L | 22281 | 1305 | 222 / 1300 | 17.08 | 18.73 | 1298 | -1.88 | -0.89 | 217 | 51 |
| A | 27695 | 10354 | 1956 / 10316 | 18.96 | 18.78 | 10293 | -0.87 | -0.83 | 1724 | 460 |
| T | 20860 | 20860 | 3900 / 20768 | 18.78 | 18.76 | 20723 | -0.94 | -0.90 | 3207 | 892 |
| PMLA | 22271 | 508 | 93 / 506 | 18.38 | 19.42 | 504 | -1.29 | -0.56 | 91 | 22 |
| PMLAT | 15432 | 642 | 116 / 638 | 18.18 | 19.64 | 636 | -1.53 | -0.81 | 112 | 29 |

No rule passed both 2024-25 and 2026 for P6, B or union. Union
priority decisions across 31 rules were 28 FAIL and 3 UNKNOWN on raw,
27 FAIL and 4 UNKNOWN on D. Union veto decisions were all FAIL.
From 2024 on raw P6, M captured 566/3534 early vs 15.04% expected
with -0.24% per sale vs -0.63%. Raw B with P captured 822/7037
vs 10.83% expected, -1.46% vs -1.62%. Neither net comparison
excludes zero. The pooled raw M passes on the single continuous
window but does not replicate in both late windows.

From 2024 on D, T left 15,536 unchanged, delayed 5,324 and skipped
6,835. Of 20,860 entries 5,428 were fallbacks. For delayed cases
with both grades known, early entries fell from 1092 to 1004 of
5308 (-1.66 pp, nominal 95% interval -2.17 to -1.20). Paired net
over 5300 sales changed by -0.80 pp (-0.97 to -0.62). Paired
precision/net changes in pp were -2.25/-0.93 before 2024,
-1.55/-0.76 in 2024-25 and -1.73/-0.79 in 2026. These are post hoc
subgroups, not a way to identify skipped watches at their old time.
The raw timing change on 17,518 paired grades was -0.13 pp
(-0.58 to +0.46). Timing effects differ by baseline.

For D plus all five from 2024, 348 selected entries had PML and
294 MLA. P and A cannot both hold, so strict majority effectively
requires L and M plus either P or A. L alone trails matched precision
by 1.65 pp and net by 0.99 pp. On TRXUSDT on 2026-12-06, original
B at 08 UTC and P6 at 16 UTC both had P and M without L or A.
D with T enters both at 16 UTC. Neither is high priority under all
five and neither has a mature early grade at the cutoff.

D with price up and OI falling (C) repeats the earlier finding,
1870/9354 early vs 18.64% matched from 2024, +1.35 pp (+0.74 to
+1.94). Exact bar control is 19.43% (+0.20 to +0.90 pp interval
for the difference). For 2024-25 it is 1195/6009 vs 19.04% monthly,
for 2026 it is 567/3219 vs 15.65%. Mean over 9337 sales is -0.82%
vs -0.97% matched (difference -0.08 to +0.38 pp). Adding M within
C only yields 1070/5407 vs 20.20% matched. The C result is
replication on previously inspected data, not independent evidence.
No live change or portfolio conclusion.
