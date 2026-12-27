# F and C coin audit frozen before replay
Pre-2024 frozen F (a0a9856) and C, individual exits and costs. One mass
batch one vote. Complete groups per outcome. No tuning or model switching.
1 Compare C with joint, correction alone, first and onset; Spearman
per batch on all names, including zero for flat ranks. Report all
and F-chose-C separately. 2 Early alerts with >=30/60% remaining to
labelled peak vs uniform, and full cycles on these, never input.
3 Exact fractional ties for first slot, second, rest, frozen F and C.
4 Last 6 closed bars quote taker share spot and perpetual separately,
and mean share, higher first. Exact pair symbol and timestamps only.
Require fully observed groups for pure flow tests. Synthetic controls
flip both buy shares on spot candle reversal; proxy, not real flow.
Combined score: sum of equal within-event midranks for frozen F, C,
spot and perpetual. Missing either feed anywhere => original F pair,
report matched complete subset and coverage. No capital limits.
5 Append-only hash-chained decision journal for shadow capture; replay
all seeds separately, decisions before grading, no live activation.
Assess combined vs F, C and group on net, early, hits and large moves.
Require positive net and net/hit above all three, positive F lifts
without best year and five top differences separately and >=16/20
synchronous F lifts beaten. Shared month maxT 9999 flips, p<=.05 for
net and hit across C, spot, perp, mean flow and combined vs F. Minimum
100 complete groups. No new holdout, no deployment.

Before viewing coverage results: supplemental matched diagnostic on
exact same names with both feeds (>=2 per group), rerank within that
subset for all methods. Never substitute this for the full-universe test.

## Execution and audit
Run files/audit_p6_fcoin.py after froute and faudit with flow caches.
Output in froute/coin (summary.csv sums/counts, annual.csv, checks.csv,
additional.csv and per-seed shadow/grades). Archived decisions recomputed
from frozen selector IDs and feature ranks, verified against F/C/uniform
before accepting scores. Journal stores only seed, entry timestamp,
selector, IDs, coverage and weights for F/C/combined. Append verified
prefix only, chain verification needs a trusted head. Not WORM storage,
not live data. No running writer, Telegram or orders. All 21 chains
checked (8976 events), real replay repeated unchanged. Same 659 list,
405 with pre-cutoff hours, 381 real mass groups and 401-464 per null.
Synthetic share inversion conditions on observed turnover, cannot
replicate order flow. Censoring, regime selection, prior reuse and
month dependence prevent independent validation.

## Results
9157 spot, 4811 perp of 9161 signals. No real batch has complete perp
coverage. Frozen combination equals F in all 381 batches. No full
universe perp or mean-flow test identifiable. Six computable primary
comparisons (C, spot and fallback vs F times two), no pass.
Full sample net/354, early/336, hit/334. Uniform .771%,17.23%,2.82%;
F 1.420%,18.17%,2.46%; C 1.104%,18.90%,2.47%. F1/2/rest net
1.508/1.333/.673%, C1/2/rest 1.591/.618/.689%. Monthly bootstrap
positive differences 11775/20000 and 18061/20000. C rank correlation
.06270 vs joint -.01094, correction .11204. C-joint difference
.07364 [.05724,.09010] vs 20/20 nulls, descriptive. C on F-chosen
C batches .11235 (145), elsewhere .02826 (209). Net C minus market
.592 pp, F .908 pp. Early >=30/60 percent counts from frozen sample:
F 10.47%/4.32%, C 11.09%/4.09%, uniform 9.53%/3.81%. Full >=60%
weighted F 1.3895, C .5, uniform 1.3251 per 334. No reliable edge.

Both feeds available for >=2 names in 368 groups (4802 alert rows).
348 net, 333 early/hit. F .122%, uniform .490%, perp .968%,
combined .766%. Perp vs F +.846 pp, +.643 omitting best year, +.429
omitting five best. Wins 20/20 on net, 12/20 hits. Full perp 2.402%
vs uniform 2.747%. Combined wins 19/20 and 15/20. Supplemental family
of 14 comparisons includes post-hoc neutral missing ranks on full list.
Adjusted p perp net .403. Neutral F+C+both 1.4525% net, 2.520% hits;
net lift .032pp, -.165 without best year, -.424 without five.
No promotion.
