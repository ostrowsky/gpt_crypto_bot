# Frozen P6 entry audit with independent market inputs

2026-12-20, offline only, TH-01 through TH-12. Protocol before outcome joins.
Freeze ff2b49a P6, B, pooled D and pooled D restricted to QVK. Keep the
same universe, entry, expiry, simple crest exit and costs of 15 bp per
side. No position limits. Use the entire p6-transfer history and five
original windows through 16 December 2026 20 UTC. No new holdout.
Record hashes of data, schedules, labels and code. Do not modify any
live collector, alert, model or order. Stop the scripts to roll back.

## Data contract

Use common BTC and ETH indicators for all 659 pairs. These test market
timing, never cross-sectional selection. Reuse hourly USD-M bookDepth
summaries (mean snapshot imbalance within 1%, last snapshot within five
minutes of hour end). Download missing days from the public Binance
archive from 2023-01-01, including the tail and any incomplete day.
Only use four consecutive fully closed UTC hours ending one hour
before the actual entry. Missing hours stay unknown. No historical
claim before 2023. This assumes live observation of the actual book,
not immediate publication of the zip file.

Fetch Coin Metrics Community daily FlowInExNtv and FlowOutExNtv.
Use the day starting three UTC midnights before entry and require
both status timestamps strictly earlier than entry. This is a guard
against later revisions, not proof of vintage availability. Also show
a clearly separate retrospective sensitivity using current revisions
over the full history. Never promote those results. Neither series
identifies transfers between exchanges or individual traders.

## Rules and decision

Evaluate positive mean book imbalance on BTC and ETH separately
and together. Test positive net withdrawals on BTC and ETH separately
and together. Also test all four together. All combinations require
complete inputs. No tuning, fallback, imputation or new winner search.
Retain QVK as a reference only. Compare with equal expected counts
within the same entry month, subtype and actual delay among eligible
observations of each stream. Report early / known, unique early peaks,
cycles, completed returns, censoring and coverage. Split 2024+ by the
original 81 vs others and prior BTC 30-day return above zero vs other.

Family of 28 tests, seven rules by four streams. Require in **both**
2024-25 and 2026 at least 100 completed sales and six contributing
months, positive mean after costs, positive early and mean lifts,
no worse mean on non-early sales. Require simultaneous lower bounds
above zero on mean and both lifts via one-sided Bonferroni monthly
bootstrap (50,000 draws, alpha .05 / 168). Additionally require both
lifts to beat within-month calendar placebos with corrected one-sided
p <= .05 / 28 on each lift in each period. Rotate the entire market
flag by whole UTC days in each month, sharing shifts across signals,
keep missingness fixed and recompute matched controls. Use 1999 seeded
draws. This is a sensitivity check, not an exchangeability guarantee.
Require positive mean and lifts on both sides of both robustness splits.
Missing support is UNKNOWN. A failed necessary test blocks promotion.
No in-sample finding authorizes use. Require future timestamped
observations frozen before outcomes, full censoring, independent
review and a separate shadow rollout decision before live use.

Run files/fetch_p6_market.py then files/audit_p6_market.py with one
BLAS thread. Outputs under .runtime/p6_market_20261220 only.

## Evidence on 2026-12-20

All 20 reference rows reproduced. 659 pairs, 4,865,171 candles,
24,684 raw P6 and 54,856 raw B observations, 42,939 D entries,
618 of those satisfying QVK. 432 rows include baselines, controls
and sensitivity cuts. Nominal two-sided monthly intervals added
for interpretation only after the first run. No threshold changes.
Output CSV SHA256 cd10889c498b5ff5d8dd4ec97c87d7cde2462e630c34aba82b294149772e3c6d.

In the rule column B and E mean BTC and ETH books, F and G mean
BTC and ETH withdrawals with status guards. Lowercase f and g
denote retrospective revisions only. Stream B denotes the original
watch type. The available local hourly cache was read only, with
incomplete days and the tail fetched from data.binance.vision.
380 of 34,700 BTC hours and 356 ETH hours missing. First usable
joint book observation 2023-01-01 08 UTC. Within each calendar
month and 4h slot, shift across observed days only. The day offset
is identical across all signals in that month, modulo available days.

* FAIL for the three book tests on each of P6, B and D.
  UNKNOWN for all three on D with QVK due to sample sizes.
* UNKNOWN for all 16 tests involving exchange flows. First usable
  BTC and ETH stamps in this revision were respectively 13 April
  and 21 September 2026. No status-eligible coverage in 2024-25.
  On all available D history, ignoring revision times as a sensitivity
  only, joint withdrawals gave 15.89% early vs 17.94% and -1.52%
  vs -0.75% per sale. No historical liquidation or identified
  inter-exchange transfer series was used.

Both books positive, from 2024, continuous observation. Percentages
after costs are unweighted per completed sale. The controls are within
the same stream. The final column counts distinct early peaks sold
near their high.

| Stream | Early / known | Matched % | Sold | Net % | Matched net % | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| P6 | 555/3974 | 16.91 | 3967 | -0.31 | +0.13 | 128 |
| B | 775/6136 | 12.25 | 6096 | +0.29 | -0.73 | 224 |
| D | 1144/6145 | 20.30 | 6139 | -0.25 | -0.27 | 290 |
| D with QVK | 16/63 | 21.57 | 63 | +2.19 | +2.04 | 4 |

B had +0.99% in 2024-25 and -1.10% in 2026. Its continuous
net lift of +1.02 pp has a nominal 95% interval [-0.58, +2.60].
In the original 81 B averaged -0.72% vs +0.55% outside. With
BTC rising it averaged +1.93% vs -1.65% otherwise. D with QVK
had 26 and 37 joint book sales in the late windows. Its 112
joint book sales over all available history gave +2.30% vs +2.78%.
No rule qualifies. This retrospective study gives no portfolio
return estimate or forward confirmation. No live journal activated.
