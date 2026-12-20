# P6 attribution and shadow observation

20 December 2026. TH-01 to TH-12. Freeze the existing transfer cohort,
all 659 spot series and original windows. Compare D, D QVK, P6 HRQV,
B NVK, D B RV, B joint books, P6 and B. Net of 15 bp each side minus
the compounded equal-weight spot open-to-open index over identical
4h intervals, rebalanced each bar among pairs with both prices.
No index costs. Missing pairs drop from each interval. This proxy
can have availability bias and cannot establish portfolio alpha.
Report graded starts, distinct cycles, other sales and mean net
capture per early sale divided by its remaining upside.

Single exit test on frozen P6 entries. Multiply ATR by 1.5 only in
the original P6 stop and resumption. Keep activation, 85% lock and
recovery rules. Require >=10% more distinct cycles in 2024-25
and no deterioration in paired excess. Other windows diagnostic.
For local books use one score, mean 1% imbalance over four hours
ending one hour before entry above zero. Use all locally cached
direct symbol matches, missing history unknown. Compare eligible B
to selected B and require improvement in early rate and excess and
positive net in each late window. No tuning or independent holdout.

Isolated shadow observer using public spot candles, frozen D ranks
and QVK. Log time of observation separately from hypothetical entry,
exclude backfill from forward evidence. No notifications, secrets,
capital or orders. Stop observer to roll back. Verify deduplication,
model parity, data coverage and first snapshot before relying on it.
No deployment of trading changes.

## Evidence and operations

Run files/audit_p6_attribution.py for 60 rows in
.runtime/p6_attribution/results.json. All 24,684 original P6 stops
matched. The alternative on 2024-25 had 289 vs 264 cycles, below
the required 291. On 9,948 paired sales excess fell from -0.992%
to -1.196%. FAIL. Early capture increased from 43.01% to 47.56%
while non-early sales worsened from -3.81% to -5.00%. Average of
per-sale capture ratios differs from a ratio of pooled sums.

Continuous from 2024, excess per sale in percent. D -0.815,
D QVK +0.381, HRQV +0.082, NVK +0.137, D B RV -0.342,
B joint books -0.996. Only D QVK positive in both late periods.
Its unadjusted 5,000 entry-month bootstrap interval on 376 sales
is [-0.579, +1.389] percent using ref.resample. Full 614 sales
-0.198%. UNKNOWN. Local book 27 direct pairs through Nov 3,
2026. FAIL on observed subset, unknown elsewhere. From 2024
235/1768 vs 283/2105 early, -0.613% vs -0.538% excess.
No inferred mapping of scaled or renamed contracts.

Use pyembed/python.exe -B -u files/p6_shadow.py --loop once.
Public Binance data only, no credentials or orders. One process,
one file per UTC opening in .runtime/p6_attribution/shadow.
D QVK is a boolean on D. Rolling 1000 bars and current active
membership approximate full history. Exclude cold, missing and
late (>15 min) observations. Missing symbols suppress QVK.
Model parameters and ranks use the original pre-2024 training cut.
The observer checks rank parity against stored 2024+ predictions.
It logs entries only. Replay subsequent outcomes separately.
No startup registration. Stop with STOP file under shadow.
Check first two timely snapshots and coverage before inference.
