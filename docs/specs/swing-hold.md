# Five ways to manage multi-day entries and exits

Registered before replay, 2026-12-16. Offline diagnostic only, TH-01 through
TH-12. Run all 32 subsets including control using the same archived data,
frozen five-strategy opportunity stream and priorities as the base account
in [swing-factorial](swing-factorial.md). No automatic replacements. The
same opportunities are replayed even when portfolio exits change.

## Independent switches

* D, daily confirmation. The original ratcheting stop is updated every 4h,
  but a close below it must persist or recur at a UTC daily close. Always
  allow an exit below the initial 4 ATR loss floor on any 4h close.
* A, adaptive correction. Replace the trailing 4 ATR and 85% lock with a
  ratchet below the best close by the larger of one current daily SD and
  the 80th percentile of log drawdowns from a trailing seven-day closing
  high during past uptrends (above 25-day SMA). Use the prior 90 completed
  daily observations of the symbol, >=10 qualifying, fallback 1.5 SD.
  Cap at 2.5 SD. Keep the same initial loss protection.
* M, continuation. Train CatBoost on closed daily snapshots to estimate
  whether any 4h close in the next five days beats the current trailing
  seven-day closing high. At each eligible trailing-stop decision defer
  exit if probability >=0.45. Use closed-bar momentum, drawdown, trend
  shape, volatility, volume, market breadth and BTC. Never veto the
  initial loss floor. Report forward label rates and lift on daily
  snapshots separately from portfolio outcomes.
* C, cash. Only admit new tickets with estimated first-third probability
  >=0.15, a positive BTC return over seven days and at least half of
  quoted pairs with a valid 25-day SMA above that average. No forced
  liquidation on regime changes. Before model availability use the two
  market checks alone. Use the original candidate features and training
  labels from swing-factorial.
* P, partial. Take 25% once after the close is at least 4% and two
  entry SD above the fill in log units. The remainder keeps the slot
  until exit. Full liquidation takes precedence on simultaneous triggers.
  Release the cash at next open and charge each actual sale. Require a
  profitable size-weighted exit price retaining 80% of the rise, and a
  final sale within 24h of the peak also retaining 80%. Report the
  fraction of original units sold near the peak on qualifying cycles.

## Timing and verification

Recompute both classifiers annually through January 2024 using 80 depth-4
trees, seed 73 and learning rate 0.06. Freeze thereafter. Require 1,000
resolved and 100 positives. Purge any unfinished five-day label or gap.
For C reconstruct labels on prefixes and exclude the last 30 days of starts.
All fills at next open, ten simultaneous slots, 10% of equity capped at
cash, one ticket per symbol, 24h between starts. Use 10,000 USDT at 15
and 30 bp per side with forced final marks excluded from cycle scoring.

Test on the full archive from 2017-08-17 to 2026-12-16 16 UTC. Preserve
the prior BTC blocks through 2023, then 81 continuous pairs for 2024–25,
2026 and 2024 through cutoff without a reset. Compare mixed compounded
results separately. Keep the same >=4 day, >=8% and >=4 SD confirmed
rises and first-third clock and price tests. Verify control replication,
feature timing, gaps, loss protection, partial sizing, fees and capacity.
Require > control complete cycles and precision, positive net beating BTC
also under stress and >=100 resolved positions in each late split. Reject
failures or report unknown where insufficient. Prior research on these
windows, multiple comparisons and survivor selection preclude untouched
holdout claims. No live deployment, config or notification changes.
Rollback by stopping this research. Actual-candidate forward validation,
guardrails, shadow and canary evidence are required before adoption.

## Replay evidence, 2026-12-16

Run `pyembed\python.exe -B files\audit_swing_hold.py` on the previous
frozen archive. All four controls reproduced the prior cycle counts and
net at both cost levels. The 32 continuous ledgers independently reconciled
34,198 starts, 5,887 partial sales, daily equity, drawdowns and final cash.
The eligible late universe contained 1,939 completed multi-day rises.

| Continuous 2024–26 | Known | Early | Timely | Complete | Net | Stress |
|---|---:|---:|---:|---:|---:|---:|
| Control | 1577 | 136 | 44 | 26 | -92.30% | -95.18% |
| D | 1350 | 117 | 28 | 8 | -85.26% | -90.13% |
| A | 1958 | 159 | 34 | 6 | -95.76% | -97.63% |
| M | 1520 | 135 | 35 | 1 | -93.85% | -96.08% |
| C | 558 | 68 | 28 | 11 | -6.90% | -21.10% |
| P | 1577 | 136 | 44 | 2 | -91.33% | -94.59% |
| DAMCP | 530 | 66 | 13 | 0 | -31.83% | -41.78% |

Reject all 31 variants. None improved complete cycles over control on
either late split. DAMCP gained 631.06% including discovery but lost
27.69% in 2024–25 and 5.46% in 2026. C reduced losses in 16/16 matched
late continuous comparisons. Its early candidate rate was 239/2,265 vs
3,312/28,724 overall (0.92x). P alone retained 26 final-sale successes
but only two weighted successes, both selling 75% of units near the high.

Post hoc, among 1,426 control exits with known five-day outcomes above
the unconditional stop, M flagged 237 with 124 new highs vs 300/1,426
overall (2.49x). Only 54/237 delayed sales beat the original exit price.
With entries fixed, the count of complete cycles fell from 26 to 2. This
diagnostic excludes subsequent capacity effects. The extra control with
original fills resized to match C's mean exposure lost 51.05%. Sizing
was matched retrospectively and cannot be used as a trading rule.
