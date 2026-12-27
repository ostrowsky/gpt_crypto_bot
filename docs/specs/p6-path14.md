# P6+A lifecycle study, freeze before calculation
Same pre-2024 p6-sync mass groups, P6A, joint and C. No capital limits.
One original confirmation per alert. Fractional ties. Each batch has
equal weight. 15bp each side. Execute on open following closed bars.
1. Independent hindsight maxima for net and cycles from first open
after entry through days 3/7/14 on identical 14d complete groups.
2. Partition known alerts into outside a completed swing, in swing but
not early by price or time, early sold >24h before/after peak, near
but failing price/net, full. No labels or hindsight used for trading.
3. Trend reversal: 24h close momentum positive then nonpositive.
4. Flow reversal: trailing six closed bars taker quote share above
half then below half and below preceding six. Require valid prices,
turnover and timestamps. Same synthetic reversal mapping as exitprobe.
5. Sequential drawdown state: accumulate signed downside close changes
in prior ATR units, floor at zero, exit at 3. Combined majority of
trend weak after positive, flow weak after dominance, state >=3.
Each of 3/4/5 and combined can exit before or after original. Preserve
original exit as loss guard if then at or below entry on previous close.
Flow alone falls back to original if missing at decision, combined
uses remaining votes (two required). Cap 14 days. Compare raw original,
capped original, 3/7/14d fixed, and same group expected randomized exit
age using selected weights for both age distribution and membership.
Require positive net and both outcomes better than original, capped,
fixed and age control; positive lifts vs original omitting best year
and five best events separately; >=16/20 synchronous lifts beaten on
both and p<=.05 after shared month maxT across 24 tests, 9999 flips.
No refitting. Diagnostics 1-2 excluded from trading combinations.

## Evidence and limitations
Run files/audit_p6_path14.py after p6-exitprobe. Per-seed arrays,
events.csv, loss.csv, annual.csv and checks.csv in probe/path14.
659 symbols, 405 with pre-cutoff hours from Aug 2017. Same mass
confirmations (>=10) from Feb 2019, no portfolio or isolated alerts.
381 timestamps (9161 signals); 8638 have full 14d paths. Require all
members and original outcomes per group: 341 net, 323 cycle, 334
original loss partition. This censoring may be informative. Controls
have 401-464 groups. Synthetic flow inverts on candle reversal only,
not an independent transaction stream. Ties are fractional. A state
step uses prior ATR and buy as initial reference. Majority requires
two active votes. Monthly symmetry and independence approximate.
No untouched validation. No live changes.

Net % / cycle % on common denominators. Oracle maxima are separate
post-hoc choices and cannot be achieved by assumption.
|exit|P6A|joint|C|C net,cycle wins of 20|
|---|---|---|---|---|
|original|.797/2.881|1.125/3.256|1.159/2.554|-|
|original capped|.754/2.522|1.052/2.896|1.078/2.554|-|
|fixed3|.188/.452|-.089/.457|.242/.310|-|
|fixed7|-.059/.676|.033/.422|.167/1.238|-|
|fixed14|.389/.996|.312/1.071|.574/1.084|-|
|max3|5.297/.912|5.127/.866|4.845/1.161|-|
|max7|9.460/5.170|9.506/4.942|8.385/5.573|-|
|max14|15.569/10.176|15.635/9.593|14.044/10.991|-|
|trend|-.697/.082|-.876/.077|-.605/0|3,2|
|flow|-.218/.092|-.321/.155|-.436/.155|3,5|
|state|.423/.745|.047/.735|.868/.774|4,10|
|combined|-.481/.280|-.542/.322|-.550/.310|3,6|

C max cycles 3.75/323, 18/323, 35.5/323 beat 18,20,20 nulls.
Net maxima beat 3,1,6 nulls. Original C loss split out of 334:
205.25 outside, 66.25 not early, 34.25 too soon, 11.75 too late,
8.25 near but price/net failure, 8.25 full. On paired samples,
combined C net sum -1.875136/341 vs 3.952154/341, cycles 1/323
vs 8.25/323. Same-age expected net -0.462%, cycles 0.232%.
Net lift -1.709 pp, -1.828 without best year and -1.944 without
best five. All 12 stream/rule combinations rejected. Minimum adjusted
p .9919.
