# P6 and B entry tiers

Offline only, 2026-12-18. TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_tiers.py after p6-stages.
The frozen timing and stage inputs cover all 659 archived pairs,
including inactive ones, through the last available common research
snapshot. No portfolio constraints or live actions. Stop the runner
to roll back. Production needs separate approval, guardrails,
forward shadow and canary tests. No fresh holdout is available.

## Frozen design

Keep the p6-stages raw and A baselines, all original watches, actual
0/4/8/12/24h opens, first-third and near-peak grading, independent
first-zone exits and 15 bp cost per side. One entry per watch.
A takes a rank >=5/6 immediately or >=2/3 at a later review. At
open t all inputs end at close t-1. Missing scores cannot fire.

* D. Disable immediate entry on B. First review after 4h, then
  the remaining A checks. Leave P6 unchanged.
* E. Allow B immediately at >=2/3 with positive last 4h return,
  positive excess vs BTC over 24h with BTC present, and at least
  two continuation votes from p6-stages. This can override D.
* L. Limit chasing at every delayed check. Compare log gain from
  original watch open to last close against half the first third
  of the minimum reference log move, max(log(1.08), 4 daily SD at
  watch time). Allow a later entry if a pullback restores room.
  This is a proxy. The final trend floor and top are unknown.
* M. Fit separate P6 and B early-entry ridge logistic models on
  the same 22 timing features and mature reset labels as H. Use
  the same annual expanding split frozen at Jan 2024. Rank only
  against prior observations of that subtype and lag, with the
  same minimum sample and rare-class fallback as H.
* V. Label the top decile of historical rank at the actual entry
  as priority. Keep every other accepted signal as standard.
  No lookahead to a future upgrade or exit. V changes labels only.

Run the full 32 combinations (16 schedules with and without V),
including all single changes. V rows measure priority alone,
standard rows show the complement, the corresponding non-V row
measures total coverage. A is the empty set. Also show raw.
Report P6, B and union for the full archive, before 2024,
2024-25, 2026 and continuous 2024+. Split by watch, censor
unknown outcomes at period end. Report net mean per completed
signal, non-early mean, median, 7-day return, duplicates, paired
monthly bootstrap intervals (5000 resamples), and expected
random entry results matched by month, subtype and lag. For V
also compare to a matched random subset of its accepted parent.
Overlapping watches and repeated historical testing limit inference.

## Decision before replay

For the union, step through D,E,L,M in order before 2024, adding
only if precision improves over the parent, net and non-early
means do not fall and >=95% of each parent's actual distinct early
peaks, >=30%, >=60% and full cycles remain. Test that path and
report every variant. Both late windows must separately improve
precision vs A and matched random, preserve those same A sets
at >=95%, have >=100 sales and avoid worsening either mean vs A.
Measure intersection of pair/peak keys, so replacement with other
trends cannot conceal losses. Report a separate inherited strict
economic gate vs raw P6. Test V separately on each parent, requiring
>=100 priority sales, higher precision than standard and positive
lower 95% bound for precision vs the matched parent control with
no worse mean or non-early mean than the parent in both windows.
No promotion on diagnostics. Record rejections and uncertainty.

## Exploratory decomposition after opening the results

D improved precision but worsened mean return outside early entries.
Compare A and D on the same B watches with all five opens available
in the window and fully known grades and sales for any accepted
entries in both rules. Require the initial H score. Report counts
and net contribution of early and other entries per common watch,
including zero for a deliberate skip. Separate A-only and re-timed
from unchanged watches. This is a diagnostic of timing, subject to
complete-case selection. It cannot change the selection criteria.

## Replay evidence 2026-12-18

Signal selection FAIL, priority selection FAIL, economic gate FAIL.
No schedule or priority label cleared its gate across both late
windows. Independent confirmation UNKNOWN. No runtime changes.
The last 659-pair archive used in p6-timing has 4,865,171 four-hour
bars from 2017-08-17 04:00 to 2026-12-16 20:00 UTC exclusive.
554 histories end by Nov 4 or earlier. 647 pairs had P6 watches,
658 had either. 79,540 watches, 397,391 checkpoints and 15,027
finalized trends. M trained on 46,163 mature P6 and 104,636 B
checkpoints by Jan 2024. Some early-year ranks were unavailable
(199 initial H scores over the full period). No index reconstruction
or portfolio claims. Results under .runtime/p6_tiers_20261218.
Matrix, 659-pair by three sources, watch and priority-control CSVs
reproduced byte for byte. A, raw and D match the prior study.

| Full union | Early / resolved | Unique | >=30% | >=60% | Cycles | Mean / sold |
| --- | --- | --- | --- | --- | --- | --- |
| A | 8205/43311 | 6586 | 3450 | 1063 | 1901 | -0.198% / 43314 |
| D | 8217/42370 | 6579 | 3422 | 1059 | 1897 | -0.149% / 42387 |
| E | 8254/44292 | 6636 | 3511 | 1085 | 1910 | -0.243% / 44286 |
| L | 7506/39667 | 6089 | 3194 | 988 | 1722 | -0.172% / 39656 |
| M | 8059/42597 | 6483 | 3414 | 1056 | 1837 | -0.252% / 42618 |
| V | 2450/12255 | 2263 | 1038 | 290 | 671 | -0.002% / 12243 |
| DELM | 7442/39279 | 6042 | 3209 | 993 | 1679 | -0.269% / 39290 |
| DELMV | 1812/8244 | 1664 | 691 | 195 | 484 | +0.056% / 8250 |

| Continuous 2024+ | Early / resolved | Unique | >=30% | >=60% | Cycles | Mean / sold |
| --- | --- | --- | --- | --- | --- | --- |
| A | 5070/28186 | 4044 | 2070 | 568 | 1142 | -0.925% / 28111 |
| D | 5108/27574 | 4065 | 2070 | 566 | 1145 | -0.900% / 27512 |
| E | 5089/28808 | 4065 | 2104 | 577 | 1145 | -0.947% / 28727 |
| L | 4671/25987 | 3772 | 1938 | 535 | 1043 | -0.886% / 25916 |
| M | 5025/27906 | 3984 | 2041 | 559 | 1116 | -0.990% / 27837 |
| V | 1488/7988 | 1385 | 626 | 168 | 407 | -0.775% / 7971 |
| DV | 1346/6492 | 1253 | 546 | 150 | 374 | -0.820% / 6491 |
| DELM | 4683/25759 | 3758 | 1959 | 533 | 1025 | -0.962% / 25701 |
| DELMV | 1124/5352 | 1036 | 437 | 117 | 295 | -0.644% / 5350 |
| DELMStd | 3559/20407 | 2994 | 1646 | 452 | 783 | -1.046% / 20351 |

Discovery retained D alone. Its 2024+ precision delta was +0.54 pp
[0.22, 1.06] and mean delta +0.025 pp [-0.054, 0.132]. It kept
4005/4044 unique peaks, 2034/2070 at >=30%, 561/568 at >=60% and
1127/1142 cycles of A. 121 unknown grades and 183 pending exits.
Non-early mean worsened from -5.288% / 23033 to -5.407% / 22396,
including deterioration in both 2024-25 and 2026. D had 3451/18320
early in 2024-25 and 1436/8970 in 2026. DELM retained just 970/1142
cycles. DELMV beat matched precision by 1.55 pp [0.60, 2.64] vs
19.45% expected, but mean delta vs matched control included zero
[-0.31, 0.41] pp. Its 2026 net mean was -1.148% on 1918 exits vs
-1.125% on 8269 parent exits, with worse non-early outcomes.
Priority and standard counts add by watch, unique peaks may overlap.

Exploratory complete-case comparison on 33189 of 33400 B watches
since 2024. 26858 unchanged. On 5732 delayed purchases the mean
moved from -0.701% to -0.847% and early count from 945 to 1002.
The 599 skipped buys averaged -3.459% with 19 early. Per common
watch, the non-early contribution moved from -2.565% to -2.544%
and total from -0.595% to -0.558%. This retrospective decomposition
cannot identify skips at watch time. All intervals are descriptive
without multiple testing correction. The archive has been inspected
repeatedly, including the prior B4 comparison.
