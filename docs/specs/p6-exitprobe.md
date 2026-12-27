# P6+A hold decision. Offline freeze before results
Same pre-2024 mass alerts, P6+A uniform, joint and C fractional pairs,
unlimited capital, 15bp each way, original exit vs exactly +6 bars.
1. Oracle maxima for net and full separately. Never use them as inputs.
2. Correction block: log drawdown from trade high close, log move over
last two closes and log(1+bars since last highest close).
3. Flow: quote taker buy fraction in six closed bars, exact UTC matching,
same validation as C review. Synthetic null swaps buy/sell on bars whose
direction flipped vs raw, retaining turnover. Approximation only.
4. Group: fraction of original group excluding self above close 24h ago
and mean peer log return over that interval, same continuous block.
5. Simple exit forecast: trade log age and log close/entry.
Ridge for 2/3/4/5 separately and all features together. Fit annual on
prior resolved exit decisions (delayed price known strictly before Jan 1).
All signals before ranking, equal training weight per original timestamp
among eligible rows. Standardize on train. Penalty .1 on mean square
objective, intercept unpenalized. Predict incremental net on original
stake. Hold iff positive. At <20 prior groups or missing input use original
exit and count fallback. No use of future labels for decisions.
Same groups per endpoint across policies. Compare with both fixed exits
and expected random assignment of same hold count at same exit time.
Require both net and cycles above all three, positive net, lifts vs
original positive after dropping best contributing year and separately
five best groups, >=16/20 synchronized null lifts beaten on both and
9999 shared month sign flips maxT p<=.05 across 30 endpoints. No tuning.
In-sample research. No live changes.

## Accounting
Run files/audit_p6_exitprobe.py after p6-hold5. Local records under
hold5/probe include signals by seed, event means, annual and summary CSV.
All 659 identities, 405 pre-cutoff with 9372029 hours from Aug 2017.
First >=10 alert event Feb 2019. Same original candidates as parent.
381 groups, 9161 alerts, 8892 aligned pre-exit flow observations. The
20 controls contain 401-464 groups each, so count equivalence fails.
P6A equal event membership, joint and C two selections per group with
fractional ties. Missing endpoint in any member excludes that group for
all rules, giving 351 return and 333 full groups. Per alert, no portfolio.
Unresolved gaps can bias complete cases. Age and returns use prior close.
Peers restricted to members still in their entry segment. Month sign
tests assume symmetric independent month differences, not an adjustment
for earlier projects. Matched random uses expected weighted allocation
among actual sales at same bar. It cannot test market timing.
Post-hoc mixed decisions weighed 190.891/351, 82.349/351 and 49.583/351
for P6A, joint and C. Other times give no within-time discrimination.

## Rejections
Mean net % / cycle % per complete event. Rates integrate ties.
|rule|P6A|joint|C|C wins net,hit vs 20|
|---|---|---|---|---|
|base|.649/2.826|1.022/3.158|1.062/2.477|-|
|day|.453/1.241|1.051/1.448|1.144/1.502|-|
|separate oracle maxima|2.554/3.838|3.151/4.181|2.854/3.679|-|
|correction|.444/1.692|.906/1.534|.967/1.351|8,8|
|flow|.276/2.176|.728/2.047|.827/1.877|4,11|
|group|.340/2.161|.972/2.172|.943/1.351|3,6|
|simple|.287/2.210|.741/2.047|.815/1.877|2,13|
|combined|.454/1.680|.995/2.119|1.108/1.952|11,16|

Combined C active 330/351 weighted events, holds 197.75/351, net
matched +1.129%, cycle matched 6.25/333 vs 6.5/333 combined and
8.25/333 original. Net lift +.046 pp, -.175 without strongest year,
-.103 without five best. Adjusted net p .9172 and cycle p .9991.
No model passes. Oracle is strictly retrospective, never an input.
