# Multi-day coverage with a loss budget

Registered on 2026-12-16 before fitting. TH-01 to TH-12. Offline only.
Use [swing-extension](swing-extension.md) AW (adaptive risk and entry
sizing) as the 32-arm reference. Recompute plain RFO and AW plus unfiltered
smooth starts as controls. Same annual CatBoost settings, fit expanding
prefixes through January 2024, then freeze. Preserve original candidate
clocks, source priority and initial exits. No trade or notification changes.

## Independent switches

* S. Add smooth starts only after a separate continuation classifier.
  On smooth starts predict whether the mean of closing prices on days
  3, 4, 5 exceeds entry by half a daily SD and day 5 closes above entry.
  Take the top 15% training score cutoff. Require 1,000 known examples
  and 100 positives, otherwise abstain. Compare with raw smooth starts.
* A. New accumulation source. Prior 48h mean normalized range <=80%
  of preceding five-day mean. Prior 48h downside volume share below
  both 45% and the preceding share, higher 24h low and positive volume
  weighted close location. Require a rising close above prior 24h high
  close within two daily SD of five-day closing low. Use first transition.
  These are bar-based proxies for pressure. Prioritize AW then S then A.
* D. Classify time to the highest close over the next 20 days into
  <=3, <=5, <=10 and <=20 days. Use all three candidate streams, purged
  horizons and >=1,000 rows. Freeze the predicted bucket at entry. Ratchet
  by 2.5/3/4/5 ATR respectively. For the four buckets protect 90/90/85/80%
  of gain after max(4/6/8/10%, 2/3/4/5 entry SD in log space). Initial
  risk never exceeds four ATR in the signal rule. Original patient exit
  is the fallback. Duration is a forward peak-time proxy.
* B. Stage 35% of the intended budget, then once within 48h buy the
  remaining 65% if the close is >=0.5 entry SD above entry, rising and
  above the prior 12h high close. Sell before adds before new purchases.
  No borrowing or reservation. One slot and one exit for both fills.
  Require first fill, weighted price and at least half the actual units
  inside the first third for an early ticket. Report starter-only trades
  and early unit fraction separately. Charge each fill.
* C. On 2017–23 only, for each combination above maximize completed
  cycles under positive net and <=25% maximum drawdown (research choice).
  Compare AW utility cutoff offsets of 0 and -0.005 with size multipliers
  1, 0.60 and 0.35. Only change the utility gate when a model exists.
  Break ties by precision, return and smaller drawdown. If none qualifies
  hold cash and mark insufficient. Use the frozen settings in later
  periods. Report risk breaches, do not guarantee the historical limit.

## Verification and rollback

Cover all available closed 4h spot history 2017-08-17 to 2026-12-16
20 UTC, check old overlap and new cutoff. Same BTC discovery blocks,
81 continuous pairs for independent account starts in 2024–25 and 2026
and uninterrupted 2024 through cutoff. 10,000 USDT per account, ten slots,
24h between starts, no duplicate positions. Decisions use closed bars,
fills next open. Model labels use no future observations across training
boundaries or gaps. Per-side cost 15 bp and 30 bp stress. Mark final
positions to cash without treating unfinished trades as resolved.

Score unique confirmed rises of >=4 days, >=8% and >=4 SD with the same
trough and peak rules. Require first-third entry in log price before
first crossing, profitable same-ticket sale within 24h either side of
the top retaining >=80% of the rise. Require improved complete count
and precision over AW, positive net above BTC and AW including stress,
<=25% drawdown and >=100 resolved positions in both late splits. Unknown
if too few trades. Check reference replication, gaps, causal clocks,
costs, sizing and censoring. History includes earlier research and survivor
selection, multiple comparisons and in-sample selection. Rollback is to
stop the offline script. No live adoption without fresh forward evidence
on actual candidates and guarded shadow/canary tests.

## Verification, 2026-12-16

Run `pyembed\python.exe -B files\audit_swing_capture.py` using the archived
inputs and the extended Binance tail. All prior tail rows matched. The
snapshot contains 1,264,161 candles. AW and RFO reproduced both reference
windows through 2025. Independent ledger reconstruction checked 21,861
initial fills and 5,259 adds, all daily balances, final cash and drawdowns
across 32 continuous runs and two controls. The assumed 25% cap is a
selection criterion only. Two of 16 C portfolios exceeded it in 2024–26.

| Continuous 2024–26 | Known | Early | Timely | Complete | Net | Stress | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFO | 227 | 35 | 15 | 11 | +41.14% | +31.86% | 20.65% |
| AW + unfiltered smooth | 1214 | 165 | 57 | 40 | -25.87% | -40.38% | 49.30% |
| AW | 251 | 39 | 16 | 12 | +51.03% | +40.64% | 22.38% |
| S | 475 | 74 | 30 | 23 | +71.16% | +53.37% | 24.65% |
| A | 956 | 139 | 42 | 27 | -19.89% | -33.51% | 40.61% |
| D | 221 | 36 | 15 | 9 | +37.11% | +28.90% | 20.18% |
| B | 252 | 24 | 8 | 5 | +54.53% | +46.82% | 10.82% |
| C | 340 | 44 | 21 | 11 | +27.12% | +20.37% | 14.70% |
| SADBC | 851 | 79 | 25 | 9 | +1.95% | -4.63% | 20.39% |

S selected 149/465 continuation outcomes vs 1,383/4,746 before gating
(1.10x). Duration accuracy was 13,406/35,187 vs 13,307/35,187 for the
most frequent class. S captured 23/1,939 eligible rises. Its 2024–25
precision was 17/286 vs AW 10/162 and net +59.61% vs BTC +106.67%.
In 2026 alone S returned +9.52%, +4.58% at doubled costs with 6/189
complete. Of 31 variants, reject 26 and mark five unknown for insufficient
later N. Do not deploy.

Post hoc S diagnostics on the continuous grid: excluding TRX orders gave
+46.94% and 21 cycles. With the number of accepted smooth candidates
matched per UTC month before conflict handling, 100 simulations sampling
without replacement (NumPy seed 73) gave median +36.98% and 20 cycles.
Three matched or beat S net and 21 matched or beat its cycle count.
These reuse the same prices and do not establish forward significance.
