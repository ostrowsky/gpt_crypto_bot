# AW+S selection and transfer to P6, B and D

2026-12-20. Research only, TH-01 through TH-12. No live agents,
notifications, trades or budget changes. Rollback by stopping this
offline replay. Production would require independent forward evidence,
approval, rollback controls and a shadow canary. Old research windows
and the AW+S headline were already inspected. No fresh holdout.

## Protocol before new results

Run pyembed/python.exe -B files/audit_aw_selection.py followed by
files/audit_p6_transfer.py with one BLAS thread. Use the local frozen
swing-path, swing-transition and p6-tiers files. Output directory
.runtime/p6_transfer_20261220. End at the comparable 16 December 2026
20 UTC cutoff. Respect individual series starts, gaps and inactive
series. Include pre-2024, 2024-25, 2026, continuous 2024+ and entire
frozen P6 history from August 2017. For AW use all four original
runs, including the earlier discovery blocks and the later 81-pair
cohort. Never splice the two reset accounts into the continuous result.

### Attribution on original AW+S candidates

Reproduce ticket identities, paid amounts, account results and
per-trade results at 15 bp each side. Same-clock sales precede entries.
Trace overlapping starts, 24h spacing, occupancy and cash. Compare
unrestricted starts, individual same-symbol restrictions, their union,
then ten slots without cash constraints and the actual book.
Compare to fixed 10% sizing, neutral margin, neutral volatility and no
correlation adjustment. Rerun with reverse rank and 300 seeded random
within-bar permutations per run. Recompute holdings on every path.
Also compare assignment of equal weights to identical funded tickets.
Show monthly and exact-bar random selection of equal counts from the
same proposals, separate the between-time and within-time effects.
Report early signal rate, distinct early peaks, full cycles, unweighted
net per completed sale, cash-weighted per-sale return and final
account return separately. Check concentration of realized PnL. The
limited account is a diagnostic of the old finding only.

### Unconstrained transfer

All P6 and B watches keep their original exits and entry price, also
run the unchanged D confirmation schedule. Compute labels at the actual
purchase bar. Evaluate P6, B and their union both before and after D.
All signals stay in the ledger, no slots, cash, position sizing,
forced sale or suppression of other symbols. The following independent
tags are evaluated on the joint stream of each clock.

* N and H. No simultaneous or overlapping same-symbol start, and
  24h cooldown from the previous admitted start respectively.
  Also simulate both jointly, with admission recorded independently
  of other tags. Exits release a symbol at its sale open. Tie order
  is P6 then B, higher existing timing rank, then stable watch ID.
* R. Upper half rounded up of simultaneous distinct symbols under
  that priority. Keep singletons. Use only frozen causal timing
  ranks. This is a proxy, AW utility and forecast margin are not
  defined for these new candidates.
* Q. Low occupancy. Count distinct prior symbols still under the
  joint N+H schedule just after sales and before all entries. Compare
  to the median at the preceding 180 four-hour opens. Require no
  more than this median. No fixed number of slots.
* V. Pre-entry daily volatility <=4%, where AW's inverse volatility
  multiplier is at least one.
* K. Maximum positive correlation to prior active other symbols
  <=0.50 using 84 closed 4h log returns as in AW. Require aligned
  complete histories, empty book has zero penalty. Additionally
  evaluate AW's actual clipped risk weight >=10% with margin set to
  zero as an informational tag W, never invest that weight.

Test all 64 subsets of NHRQVK, applying the selected conditions
together. One diagnostic E uses launch pressure over the prior day
(number of N+H admissions) at or below its trailing 30-day median.
Missing inputs have separate counts and never qualify or disqualify
a signal as observed. No tuning. Do not pick a winner on this history.

Measure the first third of confirmed multiday moves and sales within
24 hours retaining >=80% of the move, same simple crest and maturity
rules as p6-flow. Compare selected signals to random expectations on
eligible rows matched by actual purchase month, subtype and lag, then
exact bar. Group bootstrap by month, 5000 paired resamples. Show
singleton limitations. Split by original watch and exclude unknown
labels and unfinished sales from their own denominators.

Report both the user's point criteria (>=100 sales, net per sale
strictly positive and early rate above monthly control, in each late
window) and stricter evidence (also positive lower 95% bounds for
both lifts and no worse non-early mean than eligible). Require 95%
retention of each original peak set, including >=30%, >=60% and full
cycles, before considering a hard filter. These are research tests,
not portfolio alpha. Unknown denominators or insufficient support
give UNKNOWN. Intervals are nominal, repeated research and cohort
selection preclude independent confirmation.

## Direct timing diagnostic

After the AW attribution and before inspecting transfer results,
test the original AW calendar as a common market condition. At each
open release positions sold there, then measure the reference book
before any purchases. Mark a time as open when fewer than ten AW
symbols were active. Mark all P6/B arrivals at that time identically,
including simultaneous starts, with no admission limit or interaction
with their own holdings. Use the historical discovery and continuous
AW records, mask gaps and days before the first AW proposal, and
report the complement and a separate check excluding the 81 reference
pairs. For reset windows also compare the original split accounts.
Separately measure the same absolute threshold on the uncapped
joint N+H activity of the 659-pair stream as a diagnostic. This
tests a transfer of the actual exclusion times vs the relative
activity proxies. These are exploratory checks, not new winners.

### Sensitivities after inspecting the matrix

Run files/audit_aw_calendar.py after both main replays. For every
point-pass candidate report membership overlap by identical signal
IDs, net at 30 bp each way, removing five largest net observations,
outside the reference cohort, removing same-symbol same-open
duplicates, median, positive months and a 95% interval for absolute
mean net. Also compute direct monthly vs exact-clock controls and
diagnose how much the same-clock controls can actually randomize.
These are exploratory and cannot change the selection criteria.

## Evidence 2026-12-20

Offline research on the same inspected archive. Reproduced AW ticket
clocks, symbols, individual payments and equity returns against the
old simulator in all four windows. The 81 continuous symbols are a
selected historical cohort. The pre-2024 block universe differs.

| AW, continuous 2024+ | Early / graded | Sales | Mean net % | Account % |
|---|---:|---:|---:|---:|
| All proposals | 127/990 | 990 | -0.303 | n/a |
| Cooldown only | 121/928 | 928 | -0.241 | n/a |
| No overlap and cooldown | 109/826 | 826 | +0.063 | n/a |
| Add ten slots without cash limit | 74/475 | 475 | +1.629 | n/a |
| Fixed 10% | 74/475 | 475 | +1.629 | +79.108 |
| Original sizing | 74/475 | 475 | +1.620 | +71.161 |
| Reverse rank | 71/473 | 473 | +1.454 | +67.671 |
| Rejected for occupied slots | 40/416 | 416 | -2.571 | n/a |
| Rejected for cash | 1/13 | 13 | -2.255 | n/a |
| Rejected for overlap | 12/86 | 86 | +0.334 | n/a |

Zero cooldown-only rejections with the book active. Attribution uses
the first blocking reason. Removing a rule changes subsequent choices.
Fixed 10% and adaptive entries differ despite equal counts. Random
within-clock order had median +70.045% account return with 127/300
draws at least as high as actual. The top five realized PnLs sum to
3557 of 7116 USDT. The conditional control on the same bars with the
same numbers of purchases scores 15.45% early, +1.69% net vs 15.58%,
+1.62% actual. Only 110 of 475 starts have unselected same-bar peers.
Monthly control is 12.92% and +0.18%. This attributes most recent
separation to timing, not robust symbol ordering. The pre-2024 mean
was +3.84% unrestricted vs +3.50% on completed funded positions.
Original split validation/test portfolios return +59.61/+9.52%,
with per-sale means +2.55/+0.34% vs unrestricted +0.03/-0.74%.
Treat these accounts separately from the uninterrupted 475 sales.

The AW calendar alone failed transfer. On D in the original AW
open vs busy hours the mean was -1.11 vs +2.21% in 2024-25 and
-1.10 vs -1.89% in 2026. Excluding the original 81 pairs gives
-1.14 vs +1.81% and -0.74 vs -2.21%. A literal threshold of
under ten active symbols on D retained just 492 graded observations
out of 27574 from 2024 with 56 early and -1.58% per sale.

### Unconstrained results

All 659 pairs, 4,865,171 candles and 79,540 watches included. All
prior raw and D reference metrics reproduced. 1,980 comparisons
over 66 rules including the baseline, five periods and six streams.
Each of 65 alternatives was checked in both late windows.

| Stream | Point PASS | FAIL | UNKNOWN | Strict PASS |
|---|---:|---:|---:|---:|
| Raw P6 | 3 | 43 | 19 | 0 |
| Raw B | 2 | 54 | 9 | 0 |
| Raw pooled | 4 | 54 | 7 | 0 |
| D P6 | 1 | 34 | 30 | 0 |
| D B | 8 | 44 | 13 | 0 |
| D pooled | 4 | 51 | 10 | 0 |

Each pooled clock had only three distinct passing selections from
2024. For raw, VK, HVK, NVK and NHVK passed. For D, QVK, HRQV,
NRQV and NHRQV passed. N and NH give identical starts in these
last two groups of variants. The six-condition conjunction missed
minimum support in a late period. These are correlated comparisons,
not independent confirmations. No candidate qualifies for deployment.

Examples identified after looking at results, no unique winner.
Each net number is per sale after costs. Controls below are monthly.

| Stream and rule | Early / graded 2024-25 | Control % | Sold | Net % | Early / graded 2026 | Control % | Sold | Net % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw P6 HRQV | 94/459 | 18.71 | 459 | +3.200 | 106/594 | 16.74 | 595 | +0.298 |
| Raw B NVK | 24/148 | 14.71 | 144 | +0.756 | 58/320 | 13.87 | 319 | +1.972 |
| Raw pooled NVK | 28/186 | 14.70 | 181 | +0.784 | 76/424 | 15.17 | 425 | +1.756 |
| D P6 HK | 30/108 | 22.13 | 108 | +3.231 | 42/202 | 20.34 | 201 | +1.154 |
| D B RV | 330/1378 | 21.79 | 1376 | +0.521 | 246/1242 | 17.43 | 1236 | +0.156 |
| D pooled QVK | 31/113 | 26.03 | 112 | +2.085 | 61/261 | 19.66 | 263 | +1.277 |

D B RV shows nominal precision lifts in each late window but the
2026 mean falls to -0.14% at double costs. D QVK has 145/612 early
and +1.63% on 614 sales across all history, below its matched 24.70%
and +1.86% control. From 2024 it has 92/374 early (24.60%) against
21.83% matched, +1.53% on 376 sales vs +1.06% matched. Nominal
paired 95% lift intervals in pp are [-1.58,+6.82] and [-0.52,+1.68].
Absolute mean interval [-1.01,+3.85]%, median -2.89%. The subset
covers 185 pairs, 81/4065 unique early peaks and 20/1145 full cycles.
It retains +1.22% with doubled costs, +0.92% after removing five
largest returns, +1.53% on 321 sales outside the 81 and +1.52%
on 373 distinct symbol-openings. These are separate stress checks.
On 6 Dec 2026 the B via D entry at 12 UTC for TRX met QVK, the
16 UTC P6 entry did not. The early label was still censored.
No changes to runtime signal generation or portfolio management.
