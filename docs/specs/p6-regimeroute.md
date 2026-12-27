# Offline first regime router. Freeze before replay
Same mass entries and individual exits as p6-exitprobe before 2024.
Four states from BTCUSDT most recent fully closed 4h bar vs 7 and
30 days earlier: both positive up, both nonpositive down, 30d positive
only pullback, 7d positive only recovery. Missing history => pooled.
At each entry select highest mean net after fees among uniform P6A,
first signal, price onset, joint and C. Train on preceding complete
batches with every original sale strictly earlier. No swing labels
in training. Minimum 20 prior batches per state, else pooled; pooled
below 20 => joint. No silence option. No portfolio claim.
Compare paired mean net and cycle rate to identical pooled allocator
and all fixed rules. Require both higher vs pooled and best fixed per
metric, net positive, paired lifts vs pooled positive without best year
and separately five best events, beat 16/20 synchronous lifts and pass
month sign maxT on two endpoints at .05. Report fallback, actual switches,
state sample sizes. No post-hoc state winners as validation. CRASH excluded.

## Result and limitations
Run files/audit_p6_regimeroute.py with exitprobe and quality caches.
Local paired.csv and regimes.csv in probe/regimeroute. 659 list, 405
with bars from Aug 2017, first batch Feb 2019. 381 timestamps, 9161
alerts. 288 state-specific choices, 93 fallbacks. 178 choices differ
from pooled. Outcomes missing for any member censor the whole batch.
Fractional ties. 15bp per side. Sign controls have more events
(401-464); month sign tests assume approximate independence.
Prior research used the same years. No fresh validation.
|state|resolved|pooled net %|router net %|C net %|first net %|
|---|---:|---:|---:|---:|---:|
|down|133|-.758|-.497|-.703|.042|
|pullback|54|1.210|1.776|3.001|1.040|
|recovery|71|1.037|1.244|.414|1.412|
|up|96|1.618|2.404|3.052|2.612|

Router vs pooled net sums 3.48865/354 vs 1.93430/354, early
59.15753/336 vs 55.90989/336, hits 8.09520/334 vs 7.19050/334.
Net lift .439pp (.290 without best year, -.028 without best five),
18/20, p .1286. Hit lift .271pp (-.125, -.417), 16/20, p .3489.
First fixed net 4.12692/354; price fixed hits 10.68090/334.
Rejected. No change to runtime.
