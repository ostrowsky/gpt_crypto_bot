# Ranking, exhaustion exit and replacement for multi-day signals

Pre-registered 2026-12-16. Offline proxy experiment, TH-01 to TH-12.
Use [the five frozen detectors](swing-regimes.md), their independent
ticket streams, priorities, next-open execution and shared account. Reuse
the frozen stream even if an actual position exits earlier or later so all
eight combinations of these three switches see identical opportunities.
Never queue rejected signals. Keep the original assignment on exact ties.

## Interventions

* Rank (R). Train a small fixed-depth CatBoost classifier for first-third
  membership and two regressors on positive examples for remaining days
  and log upside to the peak (capped at 30 days and log 2). Rank by predicted
  probability times the geometric mean of predicted duration and upside.
  Take scores at or above the training 80th percentile, highest first.
  Features use bars through the signal close only, including normalized
  momentum, distance to lows and averages, volume, volatility, breadth,
  relative strength, shape and source. No symbol or calendar identifiers.
  Use 80 trees of depth four, learning rate 0.06, fixed seed. Expand once
  a year through January 2024, then freeze. Before 1,000 known and 100
  positive examples fall back to original order without a filter.
  Recompute training truth on historical prefixes, omit the last 30 days
  of entries and all unresolved labels. Never use realized exit fields
  in features. Report base and selected rates for unique (symbol, time)
  candidates on the executable universe, separately from accepted trades.
* Exit (E). Keep initial 4 ATR protection. Exit at next open on a break of
  the previous day's lows with negative fitted 48h slope, or after a gain
  of at least 4% and two entry SD in log units on any two of declining 48h
  slope versus a day ago, negative daily momentum, close below the prior
  day's lows and a down bar with volume >=1.5 times prior week's mean.
  No ratcheting price lock in this arm.
* Replace (S). At capacity or depleted cash replace at most one holding per
  bar. Incoming daily gain must beat zero and BTC, with positive 48h slope
  and close above the 24h mean. Victim must be at least a day old, below
  entry and falling over 24h with negative slope. Sell the worst daily
  return first. Apply both fills and costs. Do not evict same-bar buys.

## Verification, evidence and rollback

Replay 2017-08-17 through 2026-12-16 16 UTC with the same gap handling,
liquidations, 10 slots of 10%, 10,000 USDT, 15 and 30 bp per side. Report
2017–23 discovery blocks, 2024–25, 2026, uninterrupted 2024 to cutoff on
81 pairs and compounded mixed history. Later windows have previously been
studied and the survivor cohort and discovery fit prevent clean holdout
claims. Check control parity, causal features and labels, eligibility,
swaps, cash, exit clocks, repeated symbols, costs and censored positions.

Use the same confirmed >=4 day, >=8% and >=4 SD rises as before. Score
each unique early entry cycle with the same ticket's profitable exit within
24h either side of the high retaining >=80% of the trough-to-peak rise.
Require more complete cycles and higher precision than control plus net
above BTC and cash at both fees in both late split windows with >=100
resolved fills per window. Otherwise reject or mark unknown for insufficient
evidence. No deployment, runtime or notification changes. Rollback by
stopping the offline script. A fresh forward holdout on actual candidates,
guardrails and shadow/canary validation remain mandatory for any adoption.

## Verification on 2026-12-16

Replay with `pyembed\python.exe -B files\audit_swing_factorial.py` using
the archived swing-regimes inputs, frozen settings and CatBoost 1.2.10.
Control scores and net at both cost levels matched the prior replay in
all four windows. Independent reconstruction of 15,980 fills verified
individual debits, the daily values, final balances and drawdowns for
the eight continuous accounts. A replacement sells immediately before
its specific challenger buys. Earlier same-open purchases cannot spend
those proceeds. Ledgers record the replacement ID and actual debit.

There were 1,939 eligible completed rises in the continuous window.
The last fit used 3,902 positives among 27,087 known examples. Before
capital constraints, early candidates rose from 3,312/28,724 to 579/4,315
after filtering (1.16x). The ratio was 1.01x in 2024–25 and 1.76x in 2026.

| Arm | 2024–26 known | Early | Complete | Net | Stress | Mixed 2017–26 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 1577 | 136 | 26 | -92.30% | -95.18% | -53.56% |
| R | 1068 | 149 | 26 | -87.16% | -90.64% | -72.12% |
| E | 3321 | 278 | 17 | -93.49% | -97.57% | -86.25% |
| S | 2128 | 187 | 34 | -91.57% | -95.50% | -70.35% |
| RE | 1500 | 210 | 16 | -74.29% | -83.54% | -72.61% |
| RS | 1124 | 154 | 28 | -87.07% | -90.73% | -66.91% |
| ES | 3676 | 311 | 18 | -94.55% | -98.17% | -92.42% |
| RES | 1525 | 211 | 16 | -75.56% | -84.46% | -75.26% |

Reject all seven variants. Each lost money in both later windows. In RES
the first early trade exited over a day too soon in 175/211 rises.
The S account entered TRX at 0.2577 on December 6 at 04 UTC without a
direct eviction on that fill. Its exit was still unresolved at cutoff.
