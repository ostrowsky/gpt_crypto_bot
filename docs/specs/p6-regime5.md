# Regime cascade freeze before evaluation
Offline only. Parent regimeroute paired P6+A mass events before 2024 UTC.
Original five selectors, same exits and costs. No CRASH trades. Use
strictly closed 4h bars. Market features require 20 continuous names over
181 bars. Unavailable state falls back to pooled. Four hard classifiers:
A BTC/ETH mean log return over 30d and weekly momentum acceleration signs.
B majority above 30d average and majority rising over 7d.
D (risk) weekly cross-coin median volatility above monthly and average
pair correlation above .5 over last week, excluding constant returns.
F rotation: majority of alts beating BTC over week and majority expanding
turnover proxy (volume times raw close) vs preceding week. Keep observed
turnover fixed on synthetic paths. Four bins each by two boolean flags.
P soft classifier predicts four future paths (sign of equal market
log return in next 1d and subsequent 6d). Use last fully labelled
example per UTC epoch week, nearest 20 by Hamming distance over eight
bits, recent first on ties. Add one pseudo-count each. Before 20 weeks
fallback pooled. Weight past per-path selector mean net by probabilities,
shrink each mean toward pooled with 20 batch prior. Only use known
forward paths and completed original sales. Joint: average four
hard conditional expected return vectors plus P; suppress when trained
P maximum below .375. Report P also with refusal as diagnostic.
Hard states require 20 completed batches or fallback pooled, pooled
requires 20 or joint rank. All training expanding. Never train on
early/cycle labels. Report P Brier vs smoothed past frequency.
No capital cap. Compare with each fixed model, uniform, original
BTC router and pooled. Charge abstention zero return and zero hits per
available opportunity. Also compare on identical emitted events.
Require positive net and both net/cycle rates above best fixed and
pooled and BTC on all opportunities, positive pooled lifts excluding
best contributing year and five events separately, >=16/20 null lifts
beaten on both, month sign maxT p<=.05 across 6x2, 9999 flips.
No tuning. C gate exploratory: A long positive only, track excluded hits.

## Evidence
Run files/audit_p6_regime5.py after regimeroute. choices.csv, annual.csv,
checks.csv and per-seed arrays local under regimeroute/five. Same
659 identities, 405 pre-cutoff histories starting Aug 2017. Mass events
Feb 2019 to Dec 2023. 381 groups, 9161 confirmations. One group one
observation, fractional ties. Unknowns excluded for all rules by metric.
Fixed turnover uses raw hourly close times volume summed over each 4h.
A uses BTC/ETH average weekly log change minus preceding weekly change.
P predicts sign classes using mean bar log bodies over all available
names. No fresh holdout. 401-464 synthetic groups vs 381 actual.
Signs do not randomize turnover. Monthly symmetry/independence assumed.

Sums (net decimal /354, early /336, full /334). Wins vs pooled /20.
|rule|net|early|full|net wins|full wins|net adj p|full adj p|
|---|---:|---:|---:|---:|---:|---:|---:|
|pooled|1.93430|55.90989|7.19050|-|-|-|-|
|BTC|3.48865|59.15753|8.09520|-|-|-|-|
|A|3.05573|59.73192|8.03035|17|17|.6508|.9297|
|B|1.62613|58.67095|7.83925|6|13|.9988|.9497|
|D|1.76313|57.25943|7.89780|10|14|.9977|.9274|
|F|5.02837|61.06018|8.20210|19|13|.0681|.8537|
|P|1.71749|56.31112|8.23074|5|19|1|.4818|
|all|2.55134|35.93343|5.77183|12|15|.9721|1|

P Brier .77142 vs prior .76015 on 334 forecasts. All suppresses
187/381; emitted denominators 182,171,170. Pooled on those events
1.119% net, 19.756% early, 2.818% cycles. C gate (average BTC/ETH
30d positive) net 3.71826/135, early 24.25/123, full 4/122; excluded
4.25 out of 8.25 weighted C hits. Original BTC-only condition evaluated
separately on previously seen data.
F net lift vs pooled .874pp, .705 without best year, .405 without
best five. Full lift .303pp, -.057 and -.384. Post-hoc F vs first
.255pp net, .093 without best year, -.235 without five, 13/20.
F median -2.070%, 149/354 positive. Pooled and F means identical
through 2021; gains concentrated in 2022-23. None passed. No deployment.
