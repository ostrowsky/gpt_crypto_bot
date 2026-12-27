# P6+A exit review frozen before results
Parent p6-sync individual exits and mass confirmations only. Through 2023.
P6+A equal group, joint and C pairs with fractional ties. Unlimited signals.
Use all trades, one group per timestamp. No production changes.
At original sale open x reconsider using only closes through x-1.
Delay at most 6 bars. Stop delaying when:
A last 3-bar minimum no longer above preceding 3-bar minimum.
B trailing six bars log return no longer above contemporaneous market
(equal mean log close/open over available full bars).
C1 check once at x+1. Sell if previous close did not rise, otherwise
continue until first non-rising close or cap.
D drawdown from best close since entry >= max pullback recovered before
entry in 42 closes (peak to trough to new high; zero if none).
E sell normally, reenter once at next open if any of next 6 closes
breaks prior trade closing high. Exit on first close below previous
three-close minimum or 6 bars. Compound net of 15bp per side each leg.
All: wait one bar then continue if >=2 of A/B/D support and close
rises, followed by E. Control fixed delays one and six bars.
Full requires original early entry, final sale within 24h and above
80% floor, positive compounded net and equivalent net liquidation
also retaining the floor after allowing standard one-leg cost.
Freeze common complete groups across all rules per metric. Report
excluded events. Net and cycles must beat original and both delays,
positive net and both lifts positive excluding best contributing year
and separately five best events, >16 or equal 16 of 20 synchronous
controls on each lift vs original, adjusted p<=.05 on both via shared
9999 month sign flips maxT across 6 rules x 3 streams x 2 endpoints.
No selection by post hoc subgroups. No untouched holdout.

## Accounting and reproduction
Run files/audit_p6_hold5.py after p6-sync and p6-quality. Local tables
in quality_all_market/hold5: stats (including exact numerators),
checks, annual and control means. Same 659 identities, 405 with hours
from Aug 2017, 254 without. First event Feb 2019. Same P6+A batches of
>=10, no statement about solitary alerts. Bars in B compare close to
close against mean log market bar bodies. No slot or trade suppression.
E uses next opening and charges both legs. C1 means exit confirmation,
distinct from C entry. P6A uniform within batch is also the expectation
for a random pair. Pre-existing sync count mismatch remains, 381 vs
401-464. A month is one sign block; adjacent months need not be
independent. Censoring can be informative. No deployment.

## Outcome
9161 confirmations. 351/381 complete net and 333/381 complete cycle
events common to all rules. Equal event weight, ties fractional.
Mean net percent / cycle rate percent after costs.
|exit|P6+A|joint|C|C wins net, cycles out of 20|
|---|---|---|---|---|
|base|0.649 / 2.826|1.022 / 3.158|1.062 / 2.477|-|
|4h|0.514 / 1.819|0.918 / 2.085|0.971 / 1.652|-|
|24h|0.453 / 1.241|1.051 / 1.448|1.144 / 1.502|-|
|A|0.565 / 1.894|0.882 / 2.146|1.135 / 2.252|16,13|
|B|0.404 / 1.724|0.841 / 1.961|0.930 / 1.426|1,1|
|C1|0.387 / 1.492|0.865 / 1.741|0.829 / 1.502|0,8|
|D|0.612 / 2.508|0.840 / 2.705|0.952 / 2.477|2,17|
|E|0.507 / 2.565|0.669 / 2.132|0.756 / 1.727|1,0|
|all|0.411 / 1.559|0.627 / 1.153|0.674 / 1.051|0,0|

C A net lift +0.073 pp, excluding best year +0.018,
excluding five best -0.086; adjusted p .9414. No lower adjusted
p in any variant. C E 32.5/351 weighted retries. Combined lift
below or equal to all controls on both outcomes on all streams.
No pass. Maintain original exit for future comparisons.
