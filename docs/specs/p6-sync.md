# P6+A synchronous controls (offline)
Freeze before evaluation. All 659 cached symbols, complete contiguous 4h
bars before 2024 UTC, existing refreshed P6+A and swing labels. No live changes.
1. Compare counts of simultaneous groups >=10 to range of 20 synchronized
sign controls. Equal mean log close/open market shock and independent
residual signs, both log-cosh corrected. Swap wick lengths on reversals.
2. Earliest vs latest confirmation in trailing 42 bars including now
vs uniform two within group. No hard daily limit in event analysis.
3. Price onset = first close breaking preceding six closes after trailing
42-close low, missing last. Joint rank sums midranks of onset and earliest.
4. Replace extended individual exit by next open after first close with
strict minority above group entry. Same clock for ordinary benchmark.
5. Replay paired selectors on common capital, two admissions/day, 20
slots, no duplicate holdings. Joint uses both ranks and group sale.
Primary unit one batch, equal weights, same-time seasoned nonmembers
with corresponding exit. Require positive excess in >=80% month resamples,
beat >=16/20 controls, stay positive excluding best contributing year
and separately best five groups. Report net and cycles. Exploratory only.

## Accounting
Run pyembed/python.exe files/audit_p6_sync.py. For tie diagnostics call
sensitivity() separately. Results are local under pre24/sync. Rebuild
bar paths and rerun the detector on every seed. Common signs by UTC
timestamp, residuals by symbol and block. Retain wick ratios.
At least 367 consecutive bars per input segment as in the parent audit.
Original timeline starts 2017-08-17 04:00 UTC. 405 with hours, 393 with
a segment of sufficient length. 254 have no data in the period.
First qualifying mass event Feb 2019. Group membership fixed at entry.
Benchmark equal average of resolved nonmembers in warm blocks at that
time. Nonmember censoring can differ from member censoring. Signal
metrics use complete groups per metric, fractional tie weights and
exact random-pair expectation. Hit = early by first log third and time
cutoff of the existing swing, positive after 15bp each way, within 24h
of peak and selling at or above 80% of the rise. Rates per signal, no
unique trend claim. Matched intersections for differences between exits.
Month bootstrap 10000 draws, descriptive, no multiplicity correction.

Capital replay uses first batch per UTC day, seeded lottery for ties,
up to two names with no substitutes. Buy at open, 5% NAV per position
capped by cash, sell before entries. Carry stale marks, close at
resumption or write off after 42 missing bars. If the group clock
loses a member, exit remaining members after one missing bar. Mark open
positions at final available opening. Drawdown sampled every 4 hours.
Sensitivity uses 100 paired lotteries on the same real paths and hence
is not 100 independent trials.

## Findings
381 groups (9161 confirmations) vs 401-464 in controls, below every
control. Count comparability fails. Results conditional on groups only.
354 complete solo returns, 372 group returns, 336 early observations,
334 solo cycle and 331 group cycle observations (units are batches).
Percentages per alert, excess in pp over nonmembers. W counts controls
beaten on excess. Drop5 removes five best excess contributions.

|rank|exit|early|cycle|net|excess|W|Drop5|
|---|---|---:|---:|---:|---:|---:|---:|
|random|solo|17.23|2.82|0.771|0.305|20|0.075|
|first|solo|16.39|2.42|1.166|0.701|20|0.113|
|last|solo|17.13|2.84|0.692|0.227|19|-0.017|
|price|solo|16.51|3.20|0.786|0.321|17|-0.176|
|joint|solo|16.69|3.15|1.059|0.593|19|-0.016|
|random|group|17.23|0.06|-0.841|0.021|18|-0.081|
|first|group|16.39|0.03|-0.529|0.333|20|-0.015|
|last|group|17.13|0.07|-0.882|-0.020|16|-0.110|
|price|group|16.51|0.15|-1.071|-0.210|4|-0.350|
|joint|group|16.69|0.15|-0.773|0.089|15|-0.227|

First solo passes numerical excess tests (95.75% positive month draws,
+0.788 pp excluding best contributing year) as does random solo.
First vs random +0.395 pp (87.44%, 19/20, +0.370 excluding best year,
-0.086 without five best). First beats only 6/20 on cycles. Price solo
beats 20/20 on cycles but only 10/20 on net lift vs random.
Paired first group minus solo -1.486 pp net (349), -2.193 pp cycles (329).
First solo portfolio +33.98%, DD 42.22%, 511 entries, 18 hits, 9 writeoffs,
2 open, 16/20. Median across tie lotteries +8.11%, 10-90th -12.43 to
+26.14%, positive 68/100, above paired random 98/100. Joint solo
+20.09%, joint group -23.20%. No deployment or independent validation.
