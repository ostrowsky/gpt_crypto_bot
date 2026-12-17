# Swing path forecasts and AW + S transfer

2026-12-17. Offline protocol fixed before replay. TH-01 through TH-12.
No CLX or live change. All dates seen before, so this is exploratory.

## Matrix and comparisons

Use all 32 subsets. A-D run on the frozen broad UP proposals of
swing-selection, for the 593 external pairs and separately the 105 design
pairs. E switches the proposal generator, tie order and position sizing to
the original AW + S engine on its own eligible cohorts. Keep its original
gates, adaptive weights, cooldown and cash checks. Compare to UP on the
same 81 continuous design pairs in the late windows. No extrapolation of
the AW + S models to pairs they cannot score. As additional E controls
transfer the earlier duration top-15% gate and exhaustion warning of
swing-selection separately and jointly to AW + S, including a joint
overlay on ABCDE. Do not tune on these comparisons.

* A. Inspect the 24-72h period before the signal. Prefer range
  compression against the previous five days, increasing volume in
  the more recent day and increasing up-volume share. Use normalized
  true ranges and base volume. No last 24h observations in this score.
* B. Predict a sustained rebound vs a failed one on all proposals. A
  success must stay above entry at least three of five daily closes,
  end at least one entry SD above entry and never close more than
  1.5 SD below it in the first five days. Include all other cases as
  negatives. Use the causal price and volatility inputs of swing-selection
  plus the three A inputs.
* C. Forecast both maximum upside and adverse excursion of closes over
  seven days in daily SD units, each clipped to [0,8]. Rank by predicted
  upside divided by (1 + predicted downside). Same features as B.
* D. Reassess continuation every closed 4h bar. Estimate probability of
  a higher close 24h later in bins of trailing 24h and 72h momentum
  (cuts at -1, 0, +1 daily SD), 48h drawdown (-1 and -0.25 SD)
  and last candle direction. Estimate from all earlier external bars
  with observed next-day label, smoothing with 100 observations at 50%.
  If probability <=45% after the position has gained 2 log SD at a
  closing peak or is down 1 log SD from entry, sell next open. Retain
  the original exit as backstop. Do not reopen the proposal generator.
* E. For the separate old-duration and exhaustion controls, refit only
  from the archived earlier training rows with identical settings and
  verify the old gate, then take the earlier of any applicable exits.
  The entry and exit overlays never change an already closed trade.

## Timing and decision

A-C average equally weighted historical percentiles and retain the top
30% according to the training distribution. Preserve source tie order.
Fit B and C on complete prior external proposals (14-day embargo for
compatibility with previous duration target). Expanding annual fits,
>=500 eligible examples, same fixed 100-tree depth-4 CatBoost settings
as swing-selection. Freeze in January 2024, including D. No B or C
labels in features. Abstain when insufficient history. Before the first
D table use only the original stop. Check independent forecast errors.

Same 4h source hashes, gaps, next-open fills, unique log-first-third
entry, one-day exit tolerance, >=80% retention, fees and stress rules
as swing-selection. Initial 10,000 USDT, ten slots. Count early/timely/
full, unknowns, net, drawdown, BTC. Show the expected unique success
rate of random same-count proposals within month for the applicable
exit, not a random trading return. Compare full archive, pre-2024,
2024-25, 2026 and uninterrupted 2024 to cutoff. Chain AW discovery
blocks and late account for whole-archive return, with separate
marking at boundaries. Compare frozen controls before relying on results.

For each family require > reference portfolio full count and precision
in BOTH late windows with >=100 resolved fills per window. When
filtering require signal precision above matched random as well. For
economic screening require net above cash, reference and BTC including
doubled costs and <=25% drawdown. Log insufficient cases separately.
Forward validation on actual candidates is still required. Stop this
offline job for rollback. Do not change Telegram or live trading.

## Reproduction and evidence

Run `pyembed\python.exe files\audit_swing_path.py` after swing-selection,
swing-coverage, swing-capture and swing-dual. Output stays under
`.runtime/swing_path_20261217`. The alternating markets are separate
accounts. The extra matched UP calculation restricts the broad design
stream to the 81 AW symbols in the three late windows. Use the
continuous window for cumulative numbers. Annual fits were eligible
from 2021 with the last fit on 17,312 prior observations. D was estimated
from 1,105,091 pre-2024 next-day outcomes in its final table.

On the 81-pair continuous window AW + S reproduced 23 cycles on 475
resolved fills (+71.16%, 24.65% drawdown). UP on these pairs delivered
28 on 1,457 resolved fills (-93.89%). ABCDE delivered 2 on 378
(+16.99%). On the exact original fills D accelerated 218 sales,
retained none of the 23 complete cycles and gained four. The earlier
exhaustion rule alone retained 16 and gained three. It improved full
archive AW cycles from 42 to 48 only through gains before 2024.

On the external continuous window BC delivered 23 vs 15 UP portfolio
cycles. Its unrestricted 140/8,735 (1.60%) did not beat the 1.63%
monthly random expectation. Its account lost 83.22%. Of the primary
32 combinations (two references included), no modification passed.
Of the four additional controls, three lacked late sample size and
the warning variant failed. No deployment.
