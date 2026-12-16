# Market regimes, risk forecasts, pre-peak exits and complete-cycle selection

Registered 2026-12-16 before results. Offline historical proxy, TH-01 to
TH-12. Use all 32 subsets of the following rules on the same base five
candidate streams as [swing-hold](swing-hold.md), including its unmodified
control. No other interventions from prior studies. No live changes.

## Fixed rules

* R. Bull when BTC is above its 25-day SMA, rising over one week and
  >=55% of coins with SMA above it. Require positive coin change in 24h.
  Bear when BTC is below its SMA, falling over one week and breadth <45%.
  No entries there. Otherwise trade only coins beating both zero and BTC
  in 24h with positive 48h fitted gain and R squared >=0.65. Missing BTC
  context or <20 names means cash. Existing positions keep their exits.
* F. Joint CatBoost regression of returns and maximum adverse excursions
  over 3, 5, 7 and 14 days. Target next-open to horizon close and minimum
  intrabar return, clipped to [-50%,100%]. Admit if at least three return
  estimates cover round-trip cost and their four-horizon mean exceeds
  round-trip cost plus one quarter of predicted mean downside magnitude.
  Rank survivors by forecast margin.
* T. CatBoost classifier for a local top. On closes within one daily SD
  of the trailing seven-day high close and >=2 SD up from the five-day
  low close, predict no higher close over the next three days and at least
  one SD fall. Signal at the training 90th percentile or higher.
* I. Sell on an upward impulse at a new five-day closing high, up >=3 SD
  from the five-day low close, positive bar body, range >=1.5 ATR and
  volume >=2 times the prior week's mean. T and I can only advance an
  exit, from the first qualified close after fill with >=4% and >=2
  entry SD gain. Retain original protection and use the first event.
* O. Train directly on completed reference tickets. Utility = 1 for
  a complete first-third/peak cycle, minus 0.05 for a non-early entry,
  minus 0.10 times the fraction of the trough-to-peak gain missed on
  early tickets (clipped to [0,1]). Retain predictions at or above the
  training 75th percentile and order highest first ahead of F and the
  inherited tie order. No future realized outcome is a live feature.

Use closed-bar features only. R/F/O act before capital allocation.
Train expanding annual prefixes through January 2024. Freeze thereafter.
Use CatBoost with 80 iterations, depth four, learning rate 0.06, seed 73.
Require 1,000 rows and for T/O >=100 positives. Before readiness a model
has no effect. Rebuild O labels on each prefix, purge last 30 days and
exclude censored swings and future exits. Purge incomplete F and T
horizons and gaps. Quantile cutoffs use training predictions only.

## Replay, validation and rollback

Reproduce the previous control on 105 spot pairs over 2017-08-17 through
2026-12-16 16 UTC. Preserve BTC discovery blocks, later 81-name continuous
cohort, separate 2024–25 and 2026 windows plus 2024 to cutoff continuous.
Use 10,000 USDT, 10% slots limited to cash, ten names, 24h between starts,
next-open fills, costs of 15 and 30 bp each side. One sale per ticket.
Mark open trades for equity but exclude unresolved cycles from precision.
Score confirmed >=4 day rises clearing 8% and four SD, with 2.5 SD reversal.
Require the same ticket to enter within the first third by log price and
crossing time, exit profitably within 24h of the peak, retaining >=80% of
the rise. Compare complete count, precision and equity with control. Require
both objective metrics above control and net above cash and BTC at both
cost levels on both late split windows with >=100 resolved tickets each.
Report underpowered results as unknown. Previously studied windows, multiple
comparisons, survivor selection and discovery fit preclude untouched claims.
Test timing, censoring, regime logic, exit priority and account parity.
Rollback is stopping the research script. Require separate fresh evidence
on actual candidates and shadow/canary guardrails before adoption.

## Replay evidence, 2026-12-16

Run `pyembed\python.exe -B files\audit_swing_objective.py` with the previous
archived inputs. First eligible fits were T in 2019, F in 2021 and O in
2022. Control cycle counts and both cost scenarios matched across all
windows. Separate reconstruction of 28,350 continuous fills verified
daily equity, maximum drawdown, final balances and scores for 32 accounts.
There were 1,939 completed eligible trends on 81 pairs from 2024 to cutoff.

| Arm | Known | Early | Timely | Complete | Net | Stress |
|---|---:|---:|---:|---:|---:|---:|
| Control | 1577 | 136 | 44 | 26 | -92.30% | -95.18% |
| R | 994 | 105 | 29 | 18 | -76.07% | -82.19% |
| F | 830 | 85 | 32 | 19 | -32.80% | -47.45% |
| T | 1700 | 149 | 35 | 21 | -90.92% | -94.51% |
| I | 1738 | 152 | 30 | 15 | -92.53% | -95.55% |
| O | 1370 | 193 | 60 | 30 | -72.69% | -81.84% |
| FO | 544 | 78 | 29 | 18 | +23.19% | +4.69% |
| TO | 1421 | 203 | 53 | 38 | -69.83% | -80.25% |
| RFO | 227 | 35 | 15 | 11 | +41.14% | +31.86% |
| RFTIO | 240 | 38 | 15 | 6 | +17.52% | +9.36% |

O selected 231/7,812 full outcomes vs 515/28,673 across candidate starts
(1.65x). T selected 1,295/5,888 local highs vs 12,586/83,076 eligible
bars (1.45x). Neither rate is a portfolio result. The highest net RFO
account returned +54.02% in 2024–25 and -7.19% in 2026 with 88 resolved
positions in the latter. RFTIO returned +29.27% and -7.91% respectively.
No arm was profitable at doubled costs in 2026. Verdict: 27 rejected,
four unknown (RFO, RFTO, RFIO, RFTIO under 100 resolved in 2026).
No release. Mixed history includes development and pre-model periods.
