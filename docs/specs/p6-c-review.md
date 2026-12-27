# P6+A C attribution (offline, frozen before calculation)
Use pre-2024 p6-sync groups and original individual exits. No tuning.
Compare C with joint on the same groups, two slots fractional ties.
Replay all 20 synchronous controls for price outcomes. Count a group
once, complete cases by outcome, missing is unknown. Descriptive only.
1. Early with >=30% left to peak vs smaller. Positive/negative parts
of the C minus joint weight identify additions/removals, not new alerts.
2. First lower close after a post-entry close above entry, then reclaim
that prior running high strictly within the first 42 closes from entry.
Report incidence of pullbacks and reclaims separately.
3. Add one midrank to C for previous six complete spot bars' taker buy
quote share. Require complete group, positive turnover, valid quantities
and matching closes. Never synthesize missing flow. Compare C+flow to
C, joint and uniform there. No flow null on synthetic prices.
4. Seven-day forward net (open to open after 42 bars) and excess over
equal group including self. Same holding time for all names.
5. Partition early signals into full, >24h too soon, >24h too late,
or within time but failed price/net. No oracle trading.
Only new rule C+flow requires net, early and full above all baselines,
positive net, positive net and hit lifts vs C after dropping best year
and best five events separately, month maxT p<=.05 vs C on both.
Minimum 100 resolved events per endpoint. Research only.

## Reproduction and evidence
Run files/audit_p6_c_review.py after audit_p6_quality.py. Inputs require
p6_flow_20261220/{previous,current}.npz and parent caches. Use breakdown()
for the exploratory size by timing cross-tab added after the aggregate
results. No order, portfolio or live signal changes. Original 659 list,
405 with any hours, 9,372,029 hours from Aug 2017, first event Feb
2019. Parent group counts 381 vs 401-464 across synchronous controls.
No independent validation. Require agreement with reference C and joint
metrics at every timestamp including missingness. Ties integrated exactly.
All numerators below are group equivalents (one unit per two picks).
7d relative uses the signal group, not an investable market index.

On 334 cycle-resolved groups:
|rank|early|>=30% left|smaller|full|too soon|too late|price/net|
|---|---:|---:|---:|---:|---:|---:|---:|
|joint|55.5834|31.6933|23.8901|10.5175|28.9345|11.7874|4.3440|
|C|62.5|36.25|26.25|8.25|34.25|11.75|8.25|
|added|35.7813|21.9813|13.8|2.9583|20.8167|5.9278|6.0786|
|removed|28.8648|17.4246|11.4401|5.2258|15.5012|5.9652|2.1726|

Large C early 36.25 splits into 3.75 full, 25.5 too soon, 1.75 late
and 5.25 price/net. Large joint 31.6933 gives 5.6364 full and 21.3333
too soon. This is retrospective and cannot identify winners at entry.
Among 367 complete 7d groups joint/C/random pullbacks 328.166/334.833/
334.035, recoveries 250.393/260.333/259.723, net sums 1.3347/2.6375/
1.7801 in decimal units. Missing 14 groups for that horizon.

9157/9161 valid spot windows. Within 377 complete flow events:
|rank|early /334|hit /332|net sum /352|
|---|---:|---:|---:|
|random|57.8897|9.4113|2.8807|
|joint|56.0834|10.5175|3.9232|
|C|63.50|8.25|4.0572|
|C+flow|61.8333|9.50|4.0453|

C+flow rejected. Net and cycle lift vs C in pp -0.0034/+0.3765,
excluding best year -0.121/+0.142, excluding best five -0.367/-0.535.
9999 month sign flips maxT p 0.6954/0.4207, assuming symmetric independent
month differences. Not a correction for all previous research.
C minus joint strictly above controls out of 20: early 19, large 17,
small 17, week and relative 13, resume 18, net 10, cycles 1. Adverse
outcomes too soon 16, late 15, price/net failure 20. No promotion.
