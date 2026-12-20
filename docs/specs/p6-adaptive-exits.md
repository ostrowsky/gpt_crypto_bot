# Adaptive exits on fixed signals

2026-12-20. Offline only, TH-01 through TH-12. Stop replay to roll back.
Keep every P6 and D QVK entry from p6-attribution, including concurrent
entries. Freeze QVK even if simulated exits change. Same windows,
costs, market index, early labels, distinct cycles and capture. No new
holdout. No change to journal, trading, capital or Telegram. No rollout
without independent forward verification and a separate decision.

Protocol before replay. All 32 subsets including baseline, each on both
streams. Decisions use closed 4h candles, filled at next open. Keep
original P6 refined exit and D simple crest exit respectively.

* A. During first 24h sell on two successive closes below entry
  with the second at least one initial ATR below entry.
* B. When three consecutive closes rise to at least two initial ATR
  above entry before or at normal exit, switch to the concurrent
  6 ATR path if still alive. Keep all other exit settings.
* C. After 24h sell on underperformance of at least one initial daily
  sigma in log terms versus the broad index over the preceding six
  completed open-to-open intervals ending at the last candle open.
* D. Defer normal stop while profitable with rising minimum of the
  last three lows vs preceding three, for at most six more bars.
* E. After a 24h advance of two initial daily sigmas from a post-entry
  close, sell on the first lower profitable close.

A, C, E take priority over extensions. Never bridge segment boundaries.
Report unresolved observations separately. Screen each late window
(2024-25 and 2026) for >=10% more distinct cycles, capture >=47%,
other mean >=-3%, positive net and excess and no paired excess loss.
Keep D QVK separate as a small control. No optimization. Compare
monthly paired differences descriptively, no significance claim.

## Evidence 2026-12-20

Run files/audit_p6_adaptive_exits.py with pyembed. Files under
.runtime/p6_adaptive_exits hold tracks.npz and matrix.csv.
TH-01 to TH-12. All 659 series scanned. 24,684 P6 and 618 frozen
D QVK observations. Both baselines reproduced in five windows.
320 rows. FAIL for all 31 alternatives on both streams. Every P6
alternative has negative mean net and excess in both late windows.
No QVK alternative increased cycles in either late window.

Continuous from 2024. 15,067 P6 entries. Counts of distinct cycles
and percentages per completed observation. Unresolved entries,
denominators and nominal paired monthly intervals in matrix.csv.

| Rule | Sales | Cycles | Capture | Other | Net | Excess |
|---|---:|---:|---:|---:|---:|---:|
| Original | 14964 | 414 | 43.26 | -4.00 | -0.76 | -0.79 |
| A | 14991 | 375 | 36.16 | -3.35 | -0.68 | -0.54 |
| B | 14951 | 446 | 45.43 | -4.52 | -0.95 | -0.81 |
| C | 14985 | 287 | 35.63 | -3.53 | -0.88 | -0.65 |
| D | 14964 | 275 | 43.19 | -4.05 | -0.74 | -0.79 |
| E | 14969 | 301 | 38.44 | -3.57 | -0.87 | -0.71 |
| AB | 14982 | 397 | 37.83 | -3.83 | -0.87 | -0.58 |
| ABCDE | 14999 | 212 | 29.76 | -3.04 | -0.92 | -0.51 |

B increased cycles in all 16 paired combinations but lowered net
in all 16 over this continuous period. Over full history B captured
757 cycles vs 701 and all five captured 340. QVK had 20 cycles
from 376 sales since 2024. B retained 20 from 374, all five only
3 from 375. QVK B excess was +2.19% in 2024-25 and -0.12% in
2026. Regime dependence and shared signals preclude confirmation.
No production changes.
