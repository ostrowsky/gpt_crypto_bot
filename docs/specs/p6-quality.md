# P6+A quality, exploratory freeze
Use p6-sync inputs and individual exits only. End exclusive 2024 UTC.
No portfolio claim or production change. Reuse 21 complete signal tables.
Primary baseline old joint rank (lead + onset midranks); also uniform pair.
Add one equally weighted within-group midrank at a time or all five.
Higher is better. Last 42 closed 4h bars only.
A fraction of seven trailing daily blocks beating cross-market log move.
B cumulative 7d log excess over equal market.
C negative worst close drawdown over last 3d.
D negative distance above weekly low in log units.
E signed raw volume imbalance over 24h by candle direction, proxy only.
Synthetic signs retain original volume magnitudes. No fitting or threshold search.
Select two per event with fractional tie allocation. Compare complete
groups per metric, each timestamp weighted equally. No limit on capital.
Require positive net, higher early and cycle rates, higher net vs both
baselines and nonmembers. Net and cycle lifts vs joint must stay positive
without strongest year and separately five best events and beat 16/20
synchronous controls. Exact event design fixed in primary paired test:
same month sign across all groups and models, 9999 random sign flips,
one-sided max statistic over six rules and two endpoints, adjusted p<=.05
on both. Assumes symmetric independent month differences, diagnostic.
Report annual splits and unknowns. No independent holdout.

## Reproduction and limitations
Run audit_p6_sync.py then audit_p6_quality.py with pyembed. Outputs
under pre24/sync/quality_all_market. Frozen source tables from 6f80cb4.
Market feature includes all complete bars even in short segments.
Preliminary long-block-only feature run excluded. Old entry eligibility
and nonmember benchmark retain parent segment and censoring assumptions.
405/659 with pre-2024 hours from Aug 2017, first mass event Feb 2019.
381 real events vs 401-464 in controls, count matching failed. Sign tests
on actual events avoid that count mismatch, but overlapping trades and
regimes can cross month boundaries. All evidence is in-sample.
C and D can mechanically favor price-based early labels. None of the
features identifies aggressor flow. No change to orders or subscriptions.

## Rejections
Equal-weight group equivalents. Fractional numerators integrate ties.
Early /336, cycles /334, net and excess percent /354 resolved events.
Missing 45, 47 and 27 groups respectively. Wins out of 20 vs joint lift.
|rule|early|cycles|net|excess|net wins|cycle wins|net p|cycle p|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|random|57.90094|9.41126|0.771|0.305|-|-|-|-|
|joint|56.08343|10.51745|1.059|0.593|-|-|-|-|
|A|49.40|10.21667|0.281|-0.185|1|11|1|0.9976|
|B|51.33333|10.5|1.138|0.673|10|14|0.9851|0.9918|
|C|63.5|8.25|1.104|0.639|10|1|0.9868|1|
|D|59.25|7.16667|0.389|-0.076|0|0|1|1|
|E|50.91667|8.75|0.925|0.460|6|0|0.9987|1|
|all|55.5|10|1.407|0.942|13|5|0.8985|0.9988|

All vs joint net lift +0.349 pp, +0.004 without 2021, -0.238 without
five best. Median event -2.144% vs -2.355%. On 334 complete groups
mean +0.914% vs +0.604%. Annual all/joint net percent by entry year:
2019 4 groups 2.56/2.81, 2020 18 groups 1.71/-0.78, 2021 22 groups
6.13/0.57, 2022 158 groups -0.58/-1.01, 2023 152 groups 2.72/3.45.
Zero of six passed. Keep parent for comparison only.
