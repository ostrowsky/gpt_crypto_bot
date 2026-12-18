# P6 near-peak exits, independent signals

Offline protocol 2026-12-18. TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_crest.py after swing-progression.
Use its frozen P6 BUY stream, all 659 eligible pairs, including
unprofitable signals and overlapping tracks. No slot, position or cash
filter. No Binance, Telegram or production changes. Stop this runner
for rollback. A live change would require a separate switch, forward
shadow and canary on actual candidates. No new independent holdout.

## Anchor and chronology

Diagnostic on completed labels found 709 of 1817 premature exits
and 10 of 701 successful exits lacked age, amplitude or entry price
eligibility at sale. Do not use hindsight lows in the test. Reconstruct
the running low and peak from each uninterrupted segment after warmup,
resetting on a new low or 2.5 low-date daily SD reversal. Freeze
the running low just before BUY. A reset invalidates further extensions.
Never access the final leg, end date or actual early-entry status for
decisions. Decisions at 4h close execute next open.

A leg is mature when the observed closing high is >=24 bars after
the low, up >=8% and >=4 low-date SD, with buy between the bottom
and the first log-price third and the highest pre-buy close strictly
below that third. The third can move up as price rises. A sale zone
requires maturity, at least 80% retention from this observed low and
a profitable close net of 15 bp per side. Distinct from final grading.

## Ordered interventions

A. On an immature P6 stop with intact leg and buy >= running low,
wait up to 42 bars. Do not extend below one entry SD loss. Stop
on reset or a further SD decline, with the one-SD loss floor. After
maturity protect 90% of observed advance. No second deferral.

B. In the sale zone exit on a failed high. Close below previous bar
and at least half an ATR below the high, or two lower closes.

C. In the zone exit on rapid acceleration. Require >=6 low-date SD
from low, >=2 current SD in 24h and volume at least twice the prior
six-bar mean.

D. Estimate strict success of selling now among sale-zone bars.
Ridge-penalized logistic regression (swing-refinement implementation).
Fixed cutoff 0.50. Inputs include age, speed, peak distance, candle,
volume and higher-timeframe momentum. Labels require final reversal
plus executable sale. Fit on expanding previous years with >=300
bars and >=10 per class, freeze Jan 2024. Missing model does nothing.
Report late Brier score vs frozen prior and feature contrasts.

E. Separate slow advances from impulses. With 24h gain <1 current
SD and no >=2 SD surge in the past 24h, use a completed 12h lower
close vs the preceding 12h in the zone. For impulses take a new
closing high with upper wick >=40% of range and volume twice the
prior six-bar mean. First eligible exit wins in combinations.

## Decision and controls

Check all subsets. Retain each step vs last retained only with higher
unique count, precision and positive paired net on commonly known
signals across full history, 2024-25 and 2026 separately. No parameter
search or second attempt. Other combinations exploratory. Full,
pre-2024, 2024-25, 2026 and continuous 2024+ windows overlap. Preserve
original windows for grading and compare P6 to its checkpoint. Require
same trade, first third by price and crossing, sale +/-24h of closing
peak, >=80% of advance retained, net profitable. Deduplicate symbol
and peak. Missing labels or executions are unknown. Report early,
late and inadequate-price misses. No assertion of portfolio profit.

For each retained step check the effect of matched random timing on
the same changed signals, drawing uniformly among the observed zone
opens up to the parent exit for earlier exits (hindsight diagnostic).
For extensions compare to an unconditional 42-bar delay with identical
guards on the same triggers. Also report changes on 105 design vs
554 other names, by year, robustness to one extra bar of execution
lag on both sides, and paired resampling by calendar month of peak.
Selection and historical reuse invalidate confirmatory inference.

## Diagnostic controls after the ordered pass

ABCD passed the sequence. B, C and D each failed to beat the
hindsight timing control on full history. Separate the value of
the zone itself from the specific trigger. Freeze A as the fallback.
Compare ABCD with selling immediately at the first qualifying zone
close, and with a causal constant probability of selling at each
qualifying close before A. Set that probability once to reproduce
the expected count of ABCD accelerated sales before 2024. Compute
expected unique cycles analytically over all signals. Also compare
the first zone without A and log the gain from delaying under A.
These checks use the same data and do not reopen primary selection.

For robustness to the alignment between the causal low and the
scoring rule, move the live reset from 2.5 SD to 2 and to 3 SD
without moving any scoring label, entry, fitted weights or cutoffs.
Recheck ABCD. Treat both as sensitivity diagnostics only.

## Loss diagnostic

The full-sample median per executed signal deteriorated after A.
Measure non-early known entries and paired sale outcomes. Run one
safety ablation on all five windows. Disable A if the P6 decision
close is at or below break-even after costs. Preserve any ABCD exit
already taken before that decision. Quantify the cost in cycles
without promoting another rule on already inspected samples.

## Decision and evidence on 2026-12-18

Maximum comparable P6 archive 2017-08-17 04:00 through 2026-12-16
20:00 exclusive UTC, 659 eligible pairs (647 with a BUY). Gaps
and shorter records including 554 external series ending by Nov 4.
15,027 completed trends. Independent windows overlap and cannot be
summed. Source bars and volume verified against archived hashes.
Runtime artifacts under .runtime/p6_crest_20261218 include per-signal
and per-pair CSVs, matrix.csv, sequence.json, checks.json, fit.json,
sensitivity.json and per-period summaries. No funded accounts.

| Step | Full cycles / known | 2024-25 | 2026 | Decision |
| --- | --- | --- | --- | --- |
| P6 | 701 / 24244 | 264 / 10109 | 146 / 4935 | reference |
| A | 845 / 24244 | 313 / 10108 | 173 / 4935 | retain |
| AB | 989 / 24245 | 374 / 10108 | 191 / 4935 | retain |
| ABC | 1048 / 24245 | 393 / 10108 | 201 / 4935 | retain |
| ABCD | 1060 / 24245 | 395 / 10108 | 205 / 4935 | retain |
| ABCDE | 1067 / 24246 | 394 / 10108 | 209 / 4935 | reject |

Individual full counts A 845, B 850, C 794, D 806, E 853.
ABCD is a signal research checkpoint only. Same 24,684 entries,
24,244 jointly known. 678 cycles added and 319 lost, net +359,
month resampling range +275 to +452 over 87 months. One additional
early trend resolved because of the new exit. Premature exits
increased from 1817 to 2108, late fell 619 to 104, inadequate prices
518 to 384. Median absolute timing error among hits 8h to 4h.
Continuous 2024+ 414 to 610. Design 236 to 317 and external 465 to
743. With a further four-hour sale delay 515 to 894. Reconstructing
the live low at 2 or 3 SD yielded 966 or 952 vs unchanged 701.

Control results qualify the choice. A vs delay with guard alone
845 vs 736. B, C and D each lagged their retrospective uniform-zone
controls (989 vs 1069.3, 1048 vs 1060.5, 1060 vs 1063.1).
The causal random hazard was 0.3357 per qualifying opportunity,
matched to 1155 accelerations in discovery. It yielded 962.3 expected
cycles vs 1060. Selling immediately in the first zone with A gave
1033. The extra 27 have a descriptive month range of -23 to +75.
D alone adds 12 after ABC. On 21,531 resolved potential zone bars
from 2024 onward, 772/1362 scores >=0.50 were strict hits vs
5777/21531 overall, Brier 0.1820 vs 0.1965 for the training prior.
These correlated bar opportunities include hypothetical holds to
the fixed timeout. They are not independent signals.

The median executed net move went from -4.54% (24,366) to -5.46%
(24,356). Among 20,470 jointly known non-early buys, 4416 worsened
and 816 improved. The exploratory break-even guard gave 1032 cycles
(387 and 199 in the late windows) with a -4.62% median. Preserve as
a risk comparator. No economic approval, independent holdout or
runtime change.
