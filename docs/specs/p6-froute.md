# F routing v2 freeze before results, research only
All 659 identities before Jan 2024. Original 4h mass alerts and 20
synchronized histories, unchanged ranks and exits. Uniform group weights,
fractional ties. Prior fully sold cohorts only. Parent F baseline.
1 Specialize: use F state prior means shrunk toward pooled by 20
events. 2 Hierarchy: split F by positive vs nonpositive 30d BTC/ETH
average. 3 Transition: split F by change since 24h ago. Both split
means shrink toward F by 20 observations. F falls back as parent.
4 Abstain if selected mean minus one month-cluster standard error <=0
or <3 months. Use F training population or pooled if <20 in state.
5 Specialist: in negative 30d BTC/ETH use first leaders when BTC weekly
positive and otherwise stay silent. Separate 15m CRASH 24h basket
module alongside, never count these as trend hits. Combined trend:
average scores 1-3, apply 5 then 4 on chosen model.
Compare unchanged F, pooled, uniform and fixed rules. Refusals zero
on all eligible events. Also report matched emitted rows and omitted
cycles. Require both net and full above F and best fixed, positive net,
lifts positive without best year and separately five best groups, beat
16/20 F null lifts on both, maxT <=.05 on 12 tests with 9999 month flips.
Post-hoc state winners not evidence.
CRASH on intersection with local 15m stores: daily top100 prior 30d
median daily turnover proxy, >=20 complete days and previous two complete,
age 60d. Log decline >=.10 in 16 bars on >=half with >=50 observations.
Buy i+2, next trigger >=i+97. Cost 15bp each side. Same names bought
2/4/7/10/14 days later, >=50 complete members. Extra delays 1h,2h.
Own 20 common/residual log-cosh sign paths at 15m, retain turnover.
Require positive 80% month-bootstrap lower bounds on net and excess,
positive without two best, without 2021 and at 1% cost, comparable
event counts and >=16/20 null excess wins. No trading or portfolio claim.

## Execution
Run files/audit_p6_froute_crash.py with the local Claude trader/runtime
directory (history_bh and history), then files/audit_p6_froute.py after
regime5. Local artifacts under regimeroute/five/froute. Daily quote
volume approximated by sum(close*volume), off-grid 15m bars excluded.
405/659 had pre-cutoff observations, 339 entered daily universes,
37,463,338 aligned 15m bars. Original 4h pipeline has 9,372,029 hours
since Aug 2017, 381 mass groups Feb 2019-Dec 2023, 9161 confirmations.
Controls 401-464 groups. Fixed turnover and prior research selection,
overlapping observations, symmetric month sign assumption, missing
endpoints and incomplete control comparability limit conclusions.
All routing uses closed cohorts only. Gate standard error clusters by
entry month. One resolved group lacks F features; pooled fallback.
No CRASH trades included in trend hit rates.

## Trend rejections
Sums per common event count with fractional ties and zero for abstention.
Net decimal /354, early /336, hits /334. Sent net uses emitted subset.
Wins measure lift vs original F in 20 controls.
|rule|net|early|hits|net sent N|wins net/hit|adj p net/hit|
|---|---:|---:|---:|---:|---|---|
|F|5.02837|61.06018|8.2021|354|-|-|
|special|4.87153|60.98072|8.3859|354|9/16|.9955/.8605|
|hierarchy|5.13429|60.34127|7.9521|354|11/7|.9701/1|
|transition|4.60634|62.37744|8.7035|354|9/12|1/.4158|
|gate|.00663|16.95933|1.9152|88|2/10|1/1|
|defense|4.26832|32.91591|5.0167|211|3/7|.9978/.9995|
|combined|.55478|7.45933|1.3214|45|2/9|1/1|

Hierarchy net lift .030pp, .018 without best year, -.200 without five.
Transition cycle lift .150pp, .139 and .026 respectively. Defense net
2.023% on 211 vs F 2.308% matched. Combined accepts 58/381 batches;
45 net, 40 early, 40 cycle resolved. Its net 1.233% and hits 3.304%
match F on those batches. F median -2.07%, 149/354 positive.

## Separate CRASH specialist
54 detected; continuous 15d comparison on >=50 names at every endpoint
43, 32 positive. Mean net 3.073%, monthly bootstrap 80% [1.806,4.529],
median 4.142%, worst -25.874%, excess 2.742pp [1.400,4.111]. Delays
1h/2h 2.377/2.388%. Excluding two best 2.224%, excluding 2021 1.257%,
cost stress 2.354%. 17/20 excess wins but only 11-25 matched null
events and 20-35 triggers vs 54. Reject comparability. Supplemental
26h coverage 38/52 positive, 3.564%, worst -26.540%.
Post-hoc equal-weight union one trend group or one crash basket per
event, same 397 resolved opportunities, unlimited concurrent positions.
F plus crash 1.599%; defense plus crash 1.408% (2.201% on 254);
combined plus crash .473% (2.132% on 88). Distinct sign draws across
timeframes, so separate control tests, no pooled timing inference.
No rollout.
