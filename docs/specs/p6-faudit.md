# Frozen F audit before calculation
No new routing. Pre-2024 froute cache. One timestamp one event, unchanged
fees and exits. First report 20 synchronized null histories after costs
and vs uniform and nonmembers. Do not interpret as zero if not supported.
Rebuild real market at each group open with ordinary extended exit on
all warmed names; check cached nonmember return. Resolved only.
Reconstruct effective F scores and mean within-group Spearman (higher
preference vs higher net), omit undefined ties and also count as zero.
20k monthly bootstrap mean differences and one-sided fraction >0;
80% threshold vs uniform. Supplement 20k random pairs without replacement.
Fixed timing: F within defense allowed vs blocked, no expert changes.
Raw and market excess. Within-year weighted difference via year fixed
effects, omit 2021, omit top five by outcome. 1000 distinct circular
calendar shifts by whole days over 2019-23, distance >=60 both ways,
recompute original permission at shifted timestamps. Require both
contrasts beat 80%, positive within year and without five best.
Post-crash: 0<=age<14d from latest saved Claude purchase, excluding
uncovered windows and first 14 days after gaps. Report cluster counts.
No post-2023 data, holdout or live claims.

## Audit record
Run files/audit_p6_faudit.py with directory containing Claude CRASH_HOLD.json
as argument after froute. Local audit.csv, market.csv, calendar.npy,
null.csv under froute/audit. No new trading model. No new crash detection.
Frozen 71f16ac choices, parent sync exits, 15bp per side. Uniform or
two equally weighted names with exact averaging over ties, one vote
per timestamp. 659 identities, 405 with hours, 381 mass events, 354
with all member exits. Market 8335 members + 98153 resolved other
name-events, 176 unresolved nonmembers omitted. Selection and censoring
can bias results. Regime history is not an independent holdout.

Nulls: 4h log close/open split into equal market and residual. Independent
random signs for market per time and residual per symbol/time, subtract
log cosh of each component. Mirror wicks on reversal, keep turnover fixed,
rerun entries, rank and online training. 367-431 resolved events per seed.
Net mean +.024% across 20 seeds, median -.257%, 8/20 positive. 80% interval
on mean over seeds [-.315,.387]%, compatible with zero, no equivalence
proof. Mean vs uniform -.059 pp. Different event counts, volatility
timing retained; this is a conditional diagnostic only.

F 1.420%, group .771%, market .513%, nonmembers .465%.
Monthly resampling positive: group 18834/20000 (80% interval on uplift
[.123,1.156] pp), market 19424/20000 [.297,1.497], others 19518/20000.
18508/20000 uniform random pair runs below F. Group edge after dropping
five best differences +.186 pp. Spearman .03384 on 319 informative
groups, .03049 assigning zero to 35 ties. C .11235/145 groups, first
-.02726/43, joint -.01903/94, price -.06851/37. Conditional slices only.

Timing year means percent. A accepted, R rejected. Excess vs full market.
|year|A/R counts|A/R net|A/R excess|
|---|---|---|---|
|2019|2/2|12.06/-6.44|3.92/1.40|
|2020|8/10|2.53/-3.43|-1.79/-1.21|
|2021|10/12|11.51/-3.04|4.00/-.16|
|2022|83/75|-1.77/-.16|.81/.98|
|2023|108/44|4.39/2.54|1.11/.86|

A-R raw/excess pp +2.196/+.342, within +1.458/+.287, no 2021
+1.449/+.116, no five +2.111/-.242. Calendar wins 824/600 of 1000.
Shifts retain 214-334 vs 211, supplemental within-year event label
rotations preserving counts give 782/605. Timing rejected. Accepted
35.264/194 early, 4.849/193 full vs rejected 25.796/142 and 3.354/141.
Adaptive gate 88 at +.008%, rejected 266 at +1.888%.

Post-crash exclude 2023 Jan 1 through Mar 14 (35 resolved events).
79 after vs 240 other, raw .942/.283%, excess .255/.780%.
Difference raw/excess pp +.659/-.525, within +.489/-.714,
no 2021 +.405/-1.219, no five +.466/-.748. Equal weight per
affected crash (14) raw -3.096%, excess -.153%. No gate justified.
