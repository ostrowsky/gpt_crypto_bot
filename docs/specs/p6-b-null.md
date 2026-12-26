# B negative controls and calendar gate, 2026-12-26
Freeze before calculation. All 659 frozen hourly series 2017 through
Dec 25 2026, split at gaps, no capital limits. Identity and five seeds
1..5 independently permute relative OHLC including opening gap together
with volume within symbol, continuous segment and UTC year. Recompound
from original prior close. Keep first row per segment. No cross-symbol
synchrony under null. This destroys timing but preserves annual drift,
calendar coverage and candle geometry. Does not prove absence of signal.
Recompute ABCDE candidates, P6A exemptions, exits, swing labels, annual
training boundaries, features and B classifier, no other filter needed.
Require identity parity with previous candidate and cycle totals.
Primary: gain in unique completed cycles over expected random thinning
matched by month with identical P6A protection, divided by raw cycles
outside P6A. Also show percentage of all cycles. Require real gain to
beat >=4 of 5 controls. Report 2019-26 and review window 2020-23.
Secondary: first two accepted per UTC day, tie within hour by P6A then B
then symbol, no future ranking. Mean net minus raw same-day mean, equal
weight per selected closed trade; raw comparator for scoring only.
Also require >=4 wins here to retain B. No significance claim.
Market hypothesis independently on raw ABCDE and B: prior UTC day
positive open-close return on >50% of symbols with 24 contiguous hours
and at least 20 pairs. Evaluate all and first two per day, compare
closed net to ungated, 2019-23, 2024-25, 2026. Require positive and
improved mean in both later periods. Diagnostics only, TH-01..12.
No Telegram or deployment. 15bp per side. Unknown outcomes excluded.

## Verdict
Identity reproduced signal keys, net, hit and B decisions. 2019-26:
11,375/14,537 early legs versus 82.0-82.8% shuffled. Of 1,382 cycles,
1,206 bypass B. B keeps 125/176 incremental versus 61.09 expected.
Primary real +36.312 pp beats 3/5; normalized by all cycles instead
+4.624 pp beats 5/5. First two per day +0.467 pp relative beats 5/5
but mean -0.713% across 4,008 closed. The same primary and secondary
win counts hold in 2020-23. Primary wins 0/5 in 2026. Reject B as
validated baseline. Do not interpret this as proving a specific cause.
Prior breadth missing for 27 alerts. B day gate mean -0.492% across
30,052 closes in 2024-25, -1.087% across 14,497 in 2026. Reject.
See local cascade/five/null/{null,market}.csv under continuation659.
First two are chronological with a within-hour tie rule, not ex post
top scores. Only B forecasts refitted. Synthetic data are controls
and never production inputs. Run audit_p6_b_null.py from the project.
