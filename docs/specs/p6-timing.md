# P6 and B confirmation timing

Frozen offline protocol 2026-12-18. TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_timing.py after p6-value.
Maximum continuous available segments of all 659 archived pairs.
Keep every original P6 confirmation and additional B trigger as a
watch, with no suppression by capital or other tickets. At most one
entry per watch. No live signals, orders or configuration changes.
Stop the runner for rollback. New-data shadow evidence and a separate
enablement switch and canary would be needed for deployment. All
historical windows have already been examined.

## Frozen five directions

Keep the simple crest exit and 15 bp costs per side. At 0, 4, 8, 12
and 24h use closed data up to the preceding candle. Buy at the actual
next open, restart all guards, recalculate remaining early eligibility,
sale and capture from that buy. Do not keep the original entry price
or early label on delayed buys. Watch-only is distinct from a BUY.
Preserve original cooldown and source overlaps. A missing checkpoint
at the end of a segment cannot trigger an entry.

Start from H, a first-third probability ranking on source, current
position relative to the low, volatility, momentum, range, volume,
relative strength to BTC and changes since the watch. Test every
subset of the following modifications, including the empty subset.

* C. Equal average of the ranks of four fitted probabilities of
  reaching +30% or +60% before -5% or -10% within 84 closing bars
  from the candidate entry. A first downside breach ends the race.
* R. Prefer low predicted risk of a drop of 1.5 local daily SD in
  log price before a gain of 2 SD in the same 84 bars. SD is frozen
  on the last close before the candidate buy.
* F. Require a later confirmation. At 4, 8, 12 and 24h require close
  above the watch open, non-decreasing last close and no intervening
  closing decline from watch open of one initial SD or more. Take the
  first qualifying checkpoint. Also test each lag in isolation,
  with and without confirmation on all raw watches and on H.
* M. Separate models and score distributions for slow and fast
  conditions according to local daily SD at decision time below or
  above the median on past initial watches. This is an observable
  volatility proxy, never a classification by the eventual peak.
* A. Reassess rank on each checkpoint. Take top sixth immediately
  (unless F), then the upper third at the first eligible later
  checkpoint. Allow promotions from below the initial threshold
  and rejection on deterioration. With F require both tests. Without
  A use the initial top third and no score updates.

Fit ridge logistic classifiers (existing penalty 10) with expanding
prior years through January 2024, then freeze. Pool the five decision
ages in training. Only fully observed 84-bar races or swing resets
by cutoff can train the respective heads. At least 400 resolved
rows per fit. Use historical prior for a class with <15 examples.
Missing scores do not pass. Normalize by prior empirical percentiles
for matching source, checkpoint and, with M, regime. Combine H and
enabled C/R blocks equally. Use corresponding historical combined
percentiles for priority. No threshold from future ranks.

## Audit and decision

Slice by original watch time, keep continuity, censor entries and
outcomes beyond each right edge. Full history, pre-2024, 2024-25,
2026 and continuous 2024+. Track original P6, B alone and union.
Use the same finalized legs and profitable strict sale within 24h
retaining 80% of bottom-to-peak growth. Count distinct symbol/peak
keys. Report early precision, coverage, unique 30/60% remaining
legs, missed and new keys, cycles, actual non-early loss, mean
net, 7-day return, unknowns and delay. For delayed entries contrast
the same selected watches at the original open (retrospective only).
Count switches of early status both ways. For random controls match
watch month, source including P6 subtype, and selected delay, sampling
eligible watches at that delay. Use expected weighted totals. Report
paired 95% month bootstrap intervals on mean differences with 5000
draws. Controls and reused periods are diagnostic.

Sequentially add C,R,F,M,A before 2024 on the union only if mean
net and early precision improve and >=90% of parent unique early
30% legs remain by count. Compare the selected rule and all five
to P6. Require in each late window at least 100 sales, improved
precision and non-early mean, positive net mean with lower bounds
above zero vs P6 and random, >=90% of original P6 counts of early,
30%, 60% legs and at least as many unique cycles. Report actual
retention separately. Do not promote the best retrospective arm.

## Results on 2026-12-18

Replacement FAIL, independent confirmation UNKNOWN. No rule passed
both late windows. Runtime unchanged. 4,865,171 archived bars on 659
pairs from 2017-08-17 04:00 to 2026-12-16 20:00 UTC exclusive,
including gaps and inactive names. 554 histories end by Nov 4 or
earlier. 647 names have P6 buys and 658 have either kind. All 79,540
initial watches and 15,027 finalized legs were included. 79,537,
79,529, 79,480 and 79,305 later opens exist at 4/8/12/24h. Raw entry
and simple sale outcomes reproduced the prior study. Overlapping
training snapshots are correlated. At the 2024 freeze there were
150,799 resolved early snapshots and 147,222 complete forward paths.

| Full history | Early / resolved | Unique | >=30% | >=60% | Cycles | Mean / sold |
| --- | --- | --- | --- | --- | --- | --- |
| P6 | 3776/24326 | 3657 | 2157 | 812 | 1033 | +0.14% / 24357 |
| B | 6494/54388 | 6494 | 3827 | 1280 | 1769 | -0.92% / 54226 |
| Raw union | 10270/78714 | 8058 | 4766 | 1643 | 2368 | -0.59% / 78583 |
| H | 4658/26325 | 4095 | 2165 | 649 | 1121 | -0.36% / 26286 |
| C | 3224/21338 | 2895 | 1851 | 676 | 815 | -0.77% / 21351 |
| R | 3724/23681 | 3293 | 2015 | 709 | 852 | -0.84% / 23676 |
| F | 3784/18219 | 3389 | 1724 | 510 | 936 | -0.12% / 18242 |
| M | 4570/26326 | 4010 | 2146 | 708 | 1101 | -0.34% / 26311 |
| A | 8205/43311 | 6586 | 3450 | 1063 | 1901 | -0.20% / 43314 |
| CRFMA | 4777/24937 | 4171 | 2237 | 797 | 1215 | +0.06% / 25008 |

Ranked rows refer to the union. The selected path kept only A.
The discovery edge over H was thin (1.206% on 15042 sales vs
1.20% on 8504). Across 2024-25 and 2026 A had 3450/18772 and
1446/9181 early, with -0.99% and -1.16% net per executed ticket.
Continuous 2024+ A had 5070/28186 early plus 122 unknowns, retained
1821 of 2133 original early keys and added 2223. 1142 full cycles
vs 578 P6 and 1319 raw union. Non-early mean -5.29% on 23033
vs P6 -4.64% on 12754. Difference in mean vs P6 had an interval
of -0.96 to +0.69 pp, vs matched random -0.04 to +0.48 pp.
The all-five rule averaged -1.01% on 14966 sales, with only
1170 unique >=30% keys and 356 >=60% vs P6 at 1247 and 406.
On the 12091 common F sales, buying retrospectively at watch time
yielded +0.32% vs -1.00% after confirmation. This earlier opportunity
cannot be identified by that confirmation at watch time.

An exploratory P6-only 8h confirmation returned +0.37% on 4874 sales
since 2024 vs -0.83% on 14961 P6. Difference vs matched random
-0.24 to +1.11 pp. Only 876 early keys and 234 cycles survived.
Supplementary checks by watch year with full follow-through gave
+1.74% on 1619, -0.015% on 1814, -0.68% on 1441. Removing five
best sales yielded +0.15% for the whole late period. A further 4h
delay gave +0.35% vs +0.37% on 4873 common sales. These sensitivities
are retrospective. Late A includes 223 duplicate symbol/open tickets
among 28308 buys, counted independently in signal measures. Trend
and cycle measures deduplicate by symbol and final peak. Signals
promoted from below the initial upper third gave 2293/12514 early
and 586 unique cycles within that subset, including overlaps.

Local .runtime/p6_timing_20261218 stores matrix.csv with 735 rows,
pairs.csv, signals.csv, sensitivity.csv, training.json, inputs.json,
gates.json and period summaries. Blank delays in the signal log are
absent buys. Actual outcomes and future peak descriptors are for
evaluation only. Confirmed equal hashes of the three core CSVs on
repeat replay. The historical windows overlap and are not additive.
