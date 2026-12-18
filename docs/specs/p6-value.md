# P6 and B entry value

Offline protocol 2026-12-18, TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_value.py after p6-continuation.
Use its full frozen 659-pair archive and uncapped signals. No trading,
message, position, production changes or portfolio inference. Stop
the runner for rollback. Require new forward evidence, separate
enablement and a live shadow canary before any production use.
All late history has been seen.

## Five frozen directions

Use all p6-entry features, including location, volatility and source,
plus pre-entry V/P/R/S blocks and annual forward T barrier forecasts
with a missing flag. The last known bar is t-1. Buy at open t. Fix
the simple crest sale across all arms, costs 15 bp per side. Independent
tickets include overlaps and historically inactive names. Do not use
entry scores to change the subsequent signal stream.

* E estimates mean net signal return using the actual simple sale.
  Fit only observed sales strictly before the cutoff. No winsorizing.
* D estimates probability of an 8% decline and expected depth of
  decline before the first 8% gain over 14 days, using closing prices.
  Include the entire window if no gain occurs. Prefer low risk on both.
* U estimates chances of reaching +15%, +30% and +60% in 14 days.
  Use all closes including recoveries, independent of the swing label.
* Q predicts expected maximum favorable and adverse excursions over
  those 14 days. Rank by favorable divided by adverse plus 0.003.
* S fits separately for original P6 and additional B. With no other
  direction active it uses the early classifier, compared to its
  pooled version H. Otherwise it changes the fitting population of
  each enabled direction. B-only excludes original P6 buys.

CatBoost depth 4, 80 trees, learning rate .06, L2 5, seed 20261218.
Binary log loss and continuous squared error. Each January through
2024 use only earlier resolved labels, then freeze. Require 400
rows per fit and 15 examples per binary class. Before enough binary
examples use the training prior if there are >=400 rows. Otherwise
no estimate. Early requires observed swing reset, D/U/Q require
all 84 consecutive closes. Keep unresolved entries in raw coverage.
Normalize scores to empirical percentiles over prior training dates
within each source (including for pooled fits), midpoint for ties.
Average ranks equally within D and U, then equally across enabled
directions. Accept the upper third of historical combined scores
within source. No use of future monthly totals in live scores.
Report missing forecasts, counts and differences in actual take rates.

## Analysis and selection

Run all 32 subsets including H, each on P6, B and union, plus raw
and previous G/T/R controls. Slice the continuous stream by entry
at full archive, pre-2024, 2024-25, 2026 and 2024+. Censor labels,
exits and fixed horizons at each right edge. Unique leg keys count
each symbol and peak once. Retain the prior 4-day, 8%, 4-SD swing
definition and strict profitable near-peak cycle. Report precision,
misses, 30/60% remaining growth, cycles, gain captured on early
sales, mean after costs on all executions, mean on non-early executions,
realized >=30% wins, 7-day result, risk and unresolved outcomes.
Residual price location can encode label eligibility. Do not apply
the old 20% rule. Distinguish the false-entry proxy from a cash loss.

Compare mean net vs raw P6 and expected random selection with
equal counts by entry month and source (including P6 subtype).
Use 5000 paired resamples of months for descriptive 95% intervals
on differences in weighted means. Random control is the ratio of
expected proceeds to expected observed count. Resampling captures
month variation, not all model uncertainty. In discovery, start at
H and retain E,D,U,Q,S in that order only on improved mean and
non-early mean and at least 90% of parent unique >=30% early count
on pooled signals. Record every other combination as exploratory.

For replacement require >=100 executed union signals, positive
mean, lower bounds above zero vs both controls, improved non-early
mean vs P6, >=90% of P6 unique early, >=30% and >=60% trend
counts, and at least P6's cycle count in both late windows. Report
actual common P6 keys separately. Check the sequential candidate
and joint rule explicitly. No retuning on late results.

## Decision on 2026-12-18

Research gate FAIL. None of the 32 rankings passed both late windows.
Forward performance UNKNOWN. This is a signal replay, no funded
portfolio or production change. The 659 archived pairs have 4,865,171
bars from 2017-08-17 04:00 through 2026-12-16 20:00 UTC exclusive.
554 shorter histories end by Nov 4. There are gaps, historical
inactive symbols and unequal warm-up. 647 pairs produced P6 entries
and 658 produced P6 or B. Among 79,540 tickets, 78,714 entry labels,
78,583 sales and 77,316 complete 14-day paths are available. There
are 15,027 finalized legs. Models lack forecasts before sufficient
resolved examples accumulate. The first pooled estimates are in 2020.
The 2024 freeze uses 30,207 early labels, 30,241 net outcomes and
29,473 complete paths. Compare late windows separately.

| Full history | Early / resolved | Unique | >=30% | >=60% | Cycles | Sale mean / n |
| --- | --- | --- | --- | --- | --- | --- |
| P6 | 3776/24326 | 3657 | 2157 | 812 | 1033 | +0.14% / 24357 |
| B | 6494/54388 | 6494 | 3827 | 1280 | 1769 | -0.92% / 54226 |
| P6+B | 10270/78714 | 8058 | 4766 | 1643 | 2368 | -0.59% / 78583 |
| H | 4438/26545 | 3907 | 2114 | 676 | 1088 | -0.37% / 26496 |
| E | 3114/24080 | 2820 | 1815 | 635 | 814 | -0.44% / 24034 |
| D | 4126/27914 | 3525 | 1569 | 445 | 1062 | +0.15% / 27843 |
| U | 2016/19584 | 1726 | 1465 | 697 | 509 | -0.79% / 19571 |
| Q | 2142/18594 | 1961 | 1148 | 411 | 569 | -0.51% / 18516 |
| S | 4476/27012 | 3971 | 2140 | 707 | 1116 | -0.39% / 26972 |
| EDUQS | 2283/19759 | 2120 | 1321 | 497 | 624 | -0.30% / 19736 |

All ranked rows above refer to the union. Large keys require a
first-third ticket with that much remaining rise to the closing
peak. Counts may include replacements of old legs by new ones.
Training thresholds need not retain a third of future rows.

Sequential selection before 2024 kept only S. Mean net rose from
1.25% on 9,264 H sales to 1.40% on 8,954 S sales. Late S outcomes
were -1.55% on 11,804 and -1.15% on 5,927. Continuous 2024+ S
captured 2,430 unique early legs and 659 cycles vs P6 at 2,133
and 578. Of P6's 1,247 large >=30% keys S kept only 674, reaching
1,295 with other keys. Its non-early mean was -4.95% on 15,184
vs -4.64% on 12,754. EDUQS yielded -1.48% and -1.64% on 7,121
and 3,120 sales respectively.

D reduced non-early losses to -3.18% on 13,430 in 2024+, yet only
captured 177 >=60% keys vs P6's 406. DS was the least negative
union variant in hindsight, -0.275% on 15,100 sales, with paired
95% difference vs P6 from -0.60 to +1.70 pp. U hit 836 net sales
>=30% out of 13,381 vs 588/14,961 for P6, but had mean -2.25%.
The 14-day probabilities are distinct from realized sale outcomes.

Additional diagnostics after the primary design include means by
entry year with full follow-through, excluding the five best per
period, and prior-vs-model error. After viewing results, match on
daily SD and ATR/price bins of 0.005 within month and source. Of
15,653 D sales since 2024, 10,432 had exchangeable peers. D mean
-0.31% vs expected -0.37%, interval -0.15 to +0.31 pp. The gap
is compatible with volatility selection. Do not promote any rule.

Local .runtime/p6_value_20261218 holds 540 comparisons in matrix.csv,
annual.csv, calibration.csv, volatility.csv, pairs.csv, signals.csv,
training.json, gates.json, inputs.json and period summaries. Empty
scores mean unknown. Actual fields are future evaluation labels.
An initial export wrote CSVs to the previous study directory. The
old study was regenerated, its report verified and paths isolated.
Repeat replay confirmed identical CSV hashes across both directories.
