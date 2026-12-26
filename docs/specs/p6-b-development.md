# B development, 2026-12-26, offline
Frozen before training. Use p6-five-filters uncapped 659 pairs through
Dec 25 UTC. 2017-18 warm-up, expanding annual 2019-26 forecasts with
resolved outcomes only. Replay fixed B scores and original exits. Raw
ABCDE denominators. Pass requires >=70% fewer resolved non-early alerts,
>=95% of original unique cycles and positive closed mean after 15bp per
side overall, 2024-25 and 2026. Other years also reported. Unknown labels
and open trades excluded from their respective metrics. No deployment.

1. Dual target. On hourly candidates blend B percentile (80%) and net
return model percentile (20%), require .78. CatBoost squared loss on
uncapped returns by source, plus closed BTC week change and own 24h vol.
2. Rescue. Fit classifier to previous out-of-year rejected hourly alerts
for early entry with full cycles weighted tenfold. Readmit only rejected
top 5% by training rank. Require >=500 prior rejects and both classes.
3. Adaptive threshold .80 +/- .05 for BTC week below/above zero and
+/- .03 for above/below past median own 24h volatility. Favor positive
market and lower volatility. Neutral BTC when data unavailable.
4. Separate P6A cycle model. Suppress only when cycle and net forecasts
both rank below 20th percentile, keeping original hourly B.
5. Keep P6A and hourly B >=.85; .60 to .85 require confirmation
at 1/2/4 hours from five filters, reprice and relabel delayed entries.
Joint: specialist P6A gate, dual score vs adaptive threshold; top
rescue adds rejected opportunities, all borderline scores within .05
below and .03 above threshold and rescues require confirmation.
Use previous CatBoost settings, no validation tuning. Paired comparisons
on symbol and trend origin; additional cycles cannot offset lost ones.
TH-01 through TH-12. Historical information study, no portfolio claim.

## Outcome

Run audit_p6_b_development.py --rebuild after the frozen five-filter run.
No rule passed. Of 242138 raw false alerts, dual leaves 73313 and retains
1288/1382 cycles (mean -0.3379% on 88112 closed). Joint leaves 77716,
retains 1245 and averages -0.3002% on 93605 closed. Rescue restores
2/51 missing cycles, 220/3498 missing early legs. Adaptive, specialist
and confirmation retain 1301, 1291 and 1326 cycles. All six variants
have negative means in both 2024-25 and 2026. Full local breakdown in
.runtime/continuation659/cascade/five/development/summary.csv.
