# Multi-day swing entry and peak exit

Registered 2026-12-16 before the first combined replay. Research only.

## Problem, objective and scope

For the operator's multi-day objective, being long before a trough or buying
after the first third cannot count as detecting the start. A late exit can
also erase the benefit of an early entry. Measure both on the SAME position.
This offline comparison does not modify the intraday objective, notifications,
overheat gate, agent, models or orders.

## Frozen maximum history and timing

Use the union of the two research lists in the local Binance spot 4h cache
(105 symbols including inactive histories), from the first available bar in
2017 through 2026-12-16 12:00 UTC. Merge only closed bars, verify overlap,
hash inputs, split gaps, never carry signals through missing data. Warm up
60 complete UTC days for daily return volatility. Reset holdings and labels
at the 2024 and 2026 boundaries. Earlier candles may warm up indicators.
2017–23 discovery, 2024–25 validation, 2026 chronological diagnostic.
Previous work has seen these years, including TRX. No untouched holdout claim.

Score completed swings as in the Claude experiment. Freeze daily log return
sample SD over the latest 60 returns (1–12% clamp) at the trough. Confirm a
peak by a 2.5 SD log drop, even when falling straight below the trough.
Require 4 days and log rise at least max(log(1.08), 4 SD). Exclude unresolved
tails. Entry must fill from the trough close until strictly before the first
close crossing one third of log gain, within that first price third. Exit
must fill within ±24h of the peak close and at or above trough + 80% of the
absolute rise, net trade positive. Report timing alone too. Count unique
cycles, all eligible alerts, incomplete outcomes and exit lags. Count one
hit per swing. A failed first attempt can be followed by a new signal.

## Predetermined comparisons

Decision at 4h close, next open fill. Flat only, 24h between entries.
Compare 24h high breakout with 2 or 3 ATR(14) trails, and the 5-day close
breakout with 50% market breadth above 25-day SMA and 3 entry SD trail
(common execution controls). Hybrid entries use 24h breakout, rising 2-day
log regression, or their union. Require positive 24h change and either
market breadth or outperformance of BTC over 24h. Also test the union with
a cap of 2 entry SD above the 5-day low. Regression requires R² ≥ 0.65
and fitted rise ≥ half a daily SD. Compare 2 and 3 ATR, and 3 ATR tightening
to 1.5 ATR once the gain reaches 2 entry SD. Trails can only rise.

Rank hybrids by harmonic mean of full-cycle precision and recall on
validation, break ties by fewer alerts then name. Also report a low-frequency
alternative (up to 3 starts per calendar day on validation, if available).
Freeze before 2026, never use future labels for entries, exits or ranking.
Compare the selected arms and controls on common dates after 0.15% per side
(fees and slippage), plus double-cost stress. Use one 10,000 USDT account
per arm with ten 10% slots, no leverage, alphabetical simultaneous fills,
no delayed queue, mark to liquidation every 4h and close at window end.
Use common continuously quoted pairs for portfolio diagnostics. Report
exclusions and compare with BTC held and cash. Signal scores cover all
eligible segments independently of slot allocation.

## Acceptance, risks and rollback

TH-01 through TH-12 apply. Verify focused edge tests, maximum replay and
matched denominators. Even a diagnostic shortlist requires better precision
AND recall than the strongest controls on both axes, positive portfolio
net above BTC and cash including stress in validation and 2026. Otherwise
reject or report unknown if evidence is incomplete. This is a historical
watchlist proxy with selection, execution and survivorship risks. A live
change requires actual candidate replay, new forward shadow and bounded
canary evidence with guardrails. Rollback is to stop running the offline
command. There is no production import or switch to change.

## Exploratory amendment after the primary result

No hybrid met the validation noise budget. Of 176 timely test exits with
early entries, only 36 passed the price and net hurdle. Keep the original
decision. Separately compare the frozen union with (a) a global eight-hour
gap between candidate batches, taking only the highest 48h R² at that close,
(b) a 3 ATR trail that additionally locks 90% of the advance from entry once
the log gain reaches max(log(1.06), 3 entry SD), and (c) both. Suppression
applies before position checks. Report all three on every split as post hoc.
Extend the shared-account diagnostic to discovery using uninterrupted BTC
blocks, cash during BTC gaps, liquidating at block boundaries. Within each
block require a continuous history from first available quote through block
end. This introduces survivor selection. Keep the primary 2024–26 account
comparison on its original fixed cohort. Never pool the results as live PnL.

## Verification and decision, 2026-12-16

Run `pyembed/python.exe files/audit_swing_cycle.py` with the local
`.runtime/regime_start_history/<symbol>/4h.npz` archives and the public
Binance 4h klines from July 10 to the cutoff under
`.runtime/swing_cycle_20261216/binance_tail/` (symbol JSON and SHA-256
receipt). The adjacent inputs, discovery, validation, test and exploratory
JSON files are local evidence. Raw data and generated outputs stay untracked.

REJECT for deployment. Across 1,263,975 candles the three chronological
windows contained 2,196, 1,671 and 659 confirmed swings. Validation chose
`either_tight`, with 43, 69 and 36 full cycles respectively. No hybrid
met the low-frequency limit. The last window had 36 hits among 4,522
resolved alerts, 69 unknown. On 81 continuously quoted pairs the account
lost 84.66% in validation and 75.32% in 2026. BTC returned +106.67% and
−49.98% respectively, with each account starting at 10,000 USDT.

Exploratory `either_lock` reached 207, 150 and 83 cycles. In 2026 it had
454 early hits, 163 timely exits and 83 complete hits on 4,484 resolved
alerts, 66 unknown. Only 13 full cycles appeared among the 747 funded
entries. Net was −82.55% in validation and −71.65% in 2026 from the same
starting balances. The throttled lock had 9 full cycles in 2026. Do not
use these post hoc comparisons to promote any rule. Replaying the amended
runner preserved all original validation and test rows exactly.
