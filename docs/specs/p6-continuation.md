# P6 and B continuation study

Offline protocol, 2026-12-18, TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_continuation.py after p6-entry.
Reuse the full uncapped P6 confirmations and additional B recoveries,
their original opens, resolutions, 659-pair archive and the same
simple crest sale. Keep P6, B-only and their union separate. No
position limit, portfolio, new cooldown, orders or Telegram. Stop
the runner to roll back. A deployment needs separate live population
shadow evidence, opt-in switch and canary. No fresh holdout remains.

## Frozen entry experiment

Use closed four-hour bars through t-1 for signals at open t. No
waiting for a future pullback. Start with a geometry control using
source, daily SD, relative ATR, running low age, distance, prior
peak and minimum required rise. Add all subsets of these five
blocks, including single blocks and all five. Use letters V, P, R,
S, T to avoid confusion with the B recovery stream.

* V estimates sustained buying pressure from signed candle volume,
  close location, changes in green/red volume and flow over 1-3 days.
  This is an OHLCV proxy without aggressor trade labels.
* P finds the first closing dip after a positive impulse from the
  running low. Use depth, observable duration, recovery fraction,
  speed and relative pullback volume. Distinguish an unfinished dip,
  a complete recovery and an absent dip.
* R uses excess returns vs synchronized BTC over 1-3 days, weak
  market resilience and positive divergence. Flag missing windows.
* S compares dispersion and ranges in the two days before the
  last 12h with earlier history, then measures breakout and release.
* T forecasts the probability of touching +1, +2 and +3 entry
  daily SD in log price before -1 SD on closing bars over 7 days.
  Use only prior resolved 42-bar paths, source, volatility, lagged
  returns and candle path. Fit fixed CatBoost classifiers with depth
  4, 80 iterations, learning rate .06, L2 5, seed 20261218 and no
  tuning. Annual forward forecasts become three input features.

Use annual expanding fits through the Jan 2024 freeze for all models.
Require 500 observations and 20 per class. Missing prior forecasts
are neutral with a missing indicator. Fit the same standardized
ridge logistic early classifier across all 32 subsets with the
existing penalty of 10. Only swing resets observable by the training
cutoff qualify. Retain score >=0.20 as the main priority tier.
Also assess a broader tier above the median training score of the
pooled stream, fixed before prediction. Neither uses future ranks.
Missing entry scores never pass. Report raw signals and the prior
p6-entry A classifier separately. Keep pre-fit periods in total coverage.

## Evaluation

Reproduce p6-entry precision on finalized labels, distinct symbol
and peak counts, false, unknown, lost and added vs original P6,
cycles, net executed sale, remaining 30/60% and 4/7-day open-to-open
net positive fractions at 15 bp per side. Do not count unavailable
labels or horizons as losses. Slice the same full stream by entry
time with right censoring at each boundary. Run full, pre-2024,
2024-25, 2026 and continuous 2024+. Windows overlap.

Compare exact expected random counts matching month and source,
also conditional on P6 subtype, daily SD bins of .025 and required
remaining rise in .5 SD bins. Report paired month bootstrap ranges
for the joint rule vs raw P6. Independent improvements require
the proposed union filter to reach >=20% on >=100 resolved entries,
beat both controls, raw P6 and geometry precision, preserve >=90%
of the raw P6 unique early count and improve both fixed-horizon
positive fractions vs P6 and geometry in each of 2024-25 and 2026.
Report exact original peaks retained separately from count. No
replacement based on early labels alone. Assess sequential additions
in V, P, R, S, T order, retaining a block when precision and both
horizon hit rates increase over the current parent in pre-2024
forward predictions at the main tier on the union. Compare this
path with the exhaustive grid without retuning on late windows.

## Exploratory follow-up fixed after seeing the primary replay

The matched comparisons use the total selected count per calendar
month and P6 subtype or B source. Rank the corresponding parent
scores within that stratum. This is retrospective and separate
from the above gate. Also measure the matched G to T precision
difference under paired monthly resampling and direction by month.

Test a deployable timing convention offline to check the mix effect.
For T and all five separately, match G's priority fraction within
each source over the preceding 90 days only. Take the corresponding
score quantile from the same prior observations. Require 100 past
scored tickets, otherwise revert to 0.20. Ignore all simultaneous
candidates for threshold setting. No retuning or promotion, even
if results improve. This is a post-hoc diagnostic on the full
stream. No trading or runtime change.

## Decision and audit evidence, 2026-12-18

Research selection FAIL. No change to P6 production, B remains an
offline stream. No candidate passed the frozen gates in both late
windows out of 31 modifications at each of two tiers. No priority
modification reached 20% in both windows. These are correlated
comparisons and reused periods. Independent forward effect UNKNOWN.

The 659 archived pairs contributed 4,865,171 bars between 2017-08-17
04:00 UTC and the exclusive boundary 2026-12-16 20:00 UTC. Records
vary in length. 554 end by Nov 4, with historical gaps and inactive
symbols included. Of 79,540 candidates, 24,684 are P6 and 54,856
additional B. 647 pairs had P6 signals and 658 had either kind.
All had synchronized BTC data at entry. There were 15,027 unique
completed legs. Unknown outcomes remain separate. Original full
stream and previous A precision counts, executed counts and cycle
counts reproduced in all periods with a common simple crest sale.

| Full history | Early / resolved | Unique | Cycles |
| --- | --- | --- | --- |
| P6 | 3776/24326 | 3657 | 1033 |
| B only | 6494/54388 | 6494 | 1769 |
| Union | 10270/78714 | 8058 | 2368 |
| G | 2001/10177 | 1910 | 511 |
| G + V | 2070/11120 | 1963 | 531 |
| G + P | 1996/10528 | 1906 | 512 |
| G + R | 2235/11669 | 2095 | 568 |
| G + S | 2095/10808 | 1967 | 543 |
| G + T | 2109/10842 | 1984 | 533 |
| PRT | 2355/12687 | 2182 | 578 |
| All five | 2342/13142 | 2153 | 588 |
| All five broad | 6858/43497 | 5675 | 1596 |

All additions include G and use the pooled stream at the 20%
threshold unless marked broad. The pre-2024 sequence rejected V,
kept P and R, rejected S and kept T. On 2024-25 and 2026 PRT
yielded 1062/5741 and 445/2717, behind G at 1023/4744 and 543/2976.
Separately PRT on P6 gave 762/3560 and 299/1716 vs PRT on B at
300/2181 and 146/1001. G and T use past position to recognize
first-third eligibility, so persistence tests matter as well.
The T path classifiers modestly improved Brier score at 1, 2 and
3 SD on 47,887 complete 2024+ paths (0.24327, 0.17650, 0.11072
vs training priors 0.24400, 0.17710, 0.11176). The 7-day path uses
closing bars while fixed return diagnostics require an open at +42.

In 2026 all five got 465/2983 and 430 unique legs (113 new, 326
lost vs P6). Broad selected 1279/9263 and 1065 legs (500 new,
78 lost). P6 was 657/4889 and 643 legs. Across 2024+ P6 showed
6505/14996 and 6077/14912 positives after 4 and 7 days, all five
4012/8780 and 3468/8740. The latter had mean -1.02% on 8755
executed sales vs -0.83% on 14961 P6 sales, no portfolio inference.

At equal monthly counts, adding R improved the 4-day positive rate
in 16/16 pairings in each late window. Early precision improved
in only 1/16 and 3/16. T improved early precision in 16/16 and
15/16 respectively. For T alone vs matched G since 2024 the
comparison was 1598/7834 vs 1520/7829. Positive in 18 of 36
months, negative in 13, 5 ties. Paired 5000-month-resample
95% difference range -0.05 to +2.25 pp. Fixed thresholds change
the selection mix, including 1914 B labels out of 7834 for T vs
1385/7795 for G. Using only previous 90 days for cutoffs returned
1007/4708 and 509/2956 with T, 891/4667 and 448/2909 with all
five. Keep T as an exploratory ranking candidate only.

Runtime directory .runtime/p6_continuation_20261218 contains input
hashes, training cutoffs, path calibration, 990 source/period/rule
rows in matrix.csv, pairs.csv, signals.csv, gates.json, marginal.csv,
followup.json and rolling.csv. Scores in signals.csv are causal
predictions. Early and net fields are future outcomes. The 400
matched comparisons and 30 rolling rows are exploratory.
