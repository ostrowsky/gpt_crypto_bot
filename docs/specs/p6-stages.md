# Staged P6 and B entries

Offline protocol, 2026-12-18, TH-01 through TH-12. Run
pyembed/python.exe -B files/audit_p6_stages.py after p6-timing.
All 659 archived pairs, including inactive symbols. Keep every
original P6 and additional B watch. Independent signals without
capital, slots, alerts or trading. Stop the runner to roll back.
A live change would require new forward evidence, separate opt-in
and shadow canary. All historical evaluation windows have been seen.

## Frozen five modifications to A

Reuse the validated 0/4/8/12/24h opens and outcomes from p6-timing,
the first-third rank H and the simple crest sale recalculated at
each actual buy. A accepts the top sixth immediately, otherwise
the first upper-third rank within a day. One buy per watch. Every
feature for a decision at open t ends at close t-1. Watches remain
observable even when they never turn into buys.

* S. Stage a candidate for review at the first rank >=0.50. Require
  an earlier such stage and a current upper-third score with positive
  watch return and the original confirmation guard before buying.
* T. Choose the first review delay at watch time. Compare daily SD
  and normalized upward 12h momentum with their trailing training
  medians. High volatility and high momentum give 4h, momentum
  alone 8h, volatility alone 12h, neither 24h. Begin reassessment
  at the assigned checkpoint, retain later chances. Include fixed
  4/8/12/24h schedules with identical logic as controls.
* Q. Require at least two of three signs of continuation using the
  most recent three closed candles. Rising lows on both transitions,
  pullback from the running high close <=0.5 current daily SD and
  positive signed volume with non-deteriorating volume balance vs
  the previous three candles. Include all closes since observation
  in pullback calculation. Signed candle volume is a proxy.
* P. Forecast at the original watch whether +8h will confirm AND
  the trade opened then will close profitably after fees. Negative
  confirmations resolve at +8h. Positive ones need an observed
  sale before training. Missing observations remain unknown. Also
  predict confirmation alone for diagnosis. At time zero average
  H with the within-source percentile of the joint prediction.
  Bring forward a top-third blend when both individual ranks are
  >=2/3. P can accelerate T, never bypass S or Q. At later reviews
  keep a quarter weight on the original prediction and three quarters
  on current rank. Test top-third P alone at zero as a control.
* R. At each checkpoint estimate competing seven-day close events,
  gain of 2 daily SD before a loss of 1.5 SD, and loss first, using
  log price from the candidate open. Neither event is possible too.
  Re-rank the difference of predicted probabilities within source
  and checkpoint. Average that percentile with H before applying P.

Use a ridge logistic model (penalty 10) with the existing timing
inputs plus observed continuation features. Expanding annual fits
using only resolved past observations through the Jan 2024 freeze.
P uses only initial features. R requires all 42 closing bars.
Require 400 rows and 15 examples per class. Missing forecasts
cannot authorize entry. Empirical reference distributions use
prior feature rows only. Scores include repeated watch ages and
must not be interpreted as independent observations.

## Selection and audit

Run all 32 combinations, including A, plus controls on P6 alone,
B alone and union with identical fees of 15 bp per side. Report
full archive, discovery before 2024, 2024-25, 2026 and continuous
2024+. Cut at the watch date, censor future outcomes at the right
edge. Keep p6-timing measures including distinct peaks, large legs,
cycles, early and non-early economics, +7d, unknowns and paired
immediate entries. Compare monthly source and delay matched random
expected outcomes. Use 5000 paired month resamples. Check matched
precision and economic changes vs A, including a sensitivity counting
at most one alert per pair and actual buy time. Preserve raw totals.
Count promotions relative to the original H. Measure joint forecast
precision and Brier error against prior rates, by source.

Sequential discovery starts at A and adds S,T,Q,P,R only if both
precision and net mean improve and >=90% of parent unique >=30%
count remains. Fixed signal-quality gate at both late windows:
>=100 sold, higher precision than A and matched random, improved
non-early mean and no worse mean than A, at least 90% of A's unique
early, >=30%, >=60% and cycle counts. Report separately the stricter
p6-timing gate vs original P6, which also requires positive mean and
lower bounds above zero vs P6 and random. No model promotion on
exploratory results. No claims about portfolio returns.

## Exploratory checks after seeing the main grid

Test A unchanged on P6 with the first B review at 4h and at 8h,
separately. These are the two fixed B schedules that improved
precision and mean over B-A while preserving >=90% of B-A large
>=30% count before 2024. This source-specific diagnostic was added
after looking at late data. It cannot change the frozen selection.
Also compare the joint 8h prediction followed by actual confirmation
to random subsets of already confirmed tickets matched on month
and subtype. Isolate the extra signal in prediction from the observed
rise that is already required to buy. Retain all periods.

## Evidence on 2026-12-18

Signal and strict selection FAIL (zero of 32 in each). Independent
confirmation UNKNOWN. Sequential discovery retained A only. No
runtime or messaging change. Local outputs under
.runtime/p6_stages_20261218 include matrix.csv (600 rows),
pairs.csv (1977 rows), signals.csv (79540 rows), forecast.json,
gates.json, training.json, split.csv and confirmed.csv.

The 659 archives span 2017-08-17 04:00 to 2026-12-16 20:00 UTC
exclusive. 4,865,171 four-hour bars, 15,027 finalized trends,
79,540 watches and 397,391 available openings. 647 names have
P6 watches and 658 have either. 554 histories end on Nov 4 or
earlier. The data are uneven and incomplete. The timing study's
raw, A and confirm8 counts and means reproduced in all windows.
Early means entry within the first log-price third of a >=4-day,
>=8%, >=4 daily SD rise. Full cycles require a sale within 24h of
the top preserving >=80% of the rise under the inherited grade.
Count each distinct pair and peak once in the unique and cycle
columns. Large moves use the buy-to-top price ratio.

| Full union | Early / resolved | Unique | >=30% | >=60% | Cycles | Mean / sold |
| --- | --- | --- | --- | --- | --- | --- |
| A | 8205/43311 | 6586 | 3450 | 1063 | 1901 | -0.198% / 43314 |
| S | 6289/30527 | 5237 | 2655 | 817 | 1511 | -0.183% / 30568 |
| T | 6755/34960 | 5568 | 2948 | 952 | 1681 | -0.212% / 34995 |
| Q | 7513/39656 | 6151 | 3194 | 974 | 1787 | -0.274% / 39668 |
| P | 7173/38045 | 5843 | 2998 | 895 | 1698 | -0.178% / 38037 |
| R | 6625/35716 | 5506 | 2956 | 905 | 1608 | -0.045% / 35724 |
| STQPR | 2469/11631 | 2285 | 1236 | 375 | 680 | +0.118% / 11652 |

| Continuous 2024+ | Early / resolved | Unique | >=30% | >=60% | Cycles | Mean / sold |
| --- | --- | --- | --- | --- | --- | --- |
| Raw P6 | 2197/14995 | 2133 | 1247 | 406 | 578 | -0.829% / 14961 |
| Raw B | 3676/33296 | 3676 | 2061 | 583 | 998 | -1.571% / 33103 |
| Raw union | 5873/48291 | 4584 | 2615 | 775 | 1319 | -1.340% / 48064 |
| A | 5070/28186 | 4044 | 2070 | 568 | 1142 | -0.925% / 28111 |
| S | 3955/19990 | 3258 | 1621 | 438 | 923 | -0.931% / 19959 |
| T | 4201/23082 | 3455 | 1761 | 500 | 1048 | -1.041% / 23036 |
| Q | 4647/26033 | 3785 | 1914 | 521 | 1075 | -0.978% / 25976 |
| P | 4541/25506 | 3682 | 1824 | 486 | 1066 | -0.892% / 25429 |
| R | 4226/24173 | 3518 | 1819 | 489 | 1018 | -0.708% / 24117 |
| STQPR | 1589/7852 | 1478 | 755 | 197 | 440 | -0.621% / 7844 |

S precision improved by 1.80 pp [0.92, 2.75] but added only 5 peaks
and lost 791. R reduced the non-early loss to 4.88% from 5.29%
while losing precision. STQPR added 12 and lost 2578. Its precision
delta interval was [-0.08, 4.86] pp and mean delta interval
[-0.64, 1.54] pp. Matched random mean was -0.641%. Merging 55
repeated entries gave -0.646%. Separately censored 2024-25 and
2026 STQPR means were -0.591% and -0.906%, precision 21.23%
and 16.76%. Window counts do not add across a censored boundary.

Joint prediction had 30734 resolved examples by the freeze. From
2024, 4565/48341 succeeded vs 1754/17776 at high scores. Brier
0.08610 vs 0.08571 for the prior. Even the +0.744% on 1582 P6
sales with prediction and confirmation compared to +0.754% for
matched confirmed watches (delta interval [-0.67, 0.70] pp).
The P6 subset fell from +1.293% in 2024-25 to -0.259% in 2026.

Exploratory B-only first review delay of 4h moved union precision
from 17.99% to 18.52% in 2024+ (5108/27574), delta interval
[0.22, 1.06] pp. 4065 unique, 2070 large >=30%, 566 >=60%,
1145 cycles. Mean -0.900% on 27512 sales, delta interval
[-0.05, 0.13] pp. Non-early mean worsened to -5.41%. Over the
whole archive B4 lost seven unique peaks and four cycles vs A.
At 8h union precision reached 19.20% since 2024 but unique
count fell to 3883. These post hoc findings need new data.
All intervals are descriptive and unadjusted for repeated tests.
