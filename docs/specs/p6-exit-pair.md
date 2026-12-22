# Paired GPT and Claude exits

2026-12-22, TH-01 through TH-12. Offline, no orders or journal
changes. Rollback by stopping replay. No deployment without forward
evidence. Register before calculation, no tuning or new holdout.

Freeze p6-transfer raw P6, raw recovery B, pooled D and D QVK
including all overlaps. Entire archive, 659 series, 15 bp per side.
Use original five windows and common entries and label clocks.
Compare original GPT (P6 refined, others simple), GPT B parallel
adaptive, Claude 4 and Claude B as specified in p6-own-depth-1220.
Use identical candles, ATR, volatility and costs. Include Claude
with parallel trail to isolate ratchet from other exit differences.
Same condition of three rising closes and two initial ATR. No
intrabar fills. Report all sales and pairwise intersections with GPT B.
Two equal-weight benchmarks on 659 spot histories, held from entry
with last price carry and 4h rebalanced with returns clipped to
[-90%,300%] and zero index change below five pairs. Compare both
per-trade retention and pooled net over pooled remaining upside.
Common distinct cycle definition. No capital constraints. Require
more cycles and improved net and both excess means in both late
windows for a directional win. Entry month resampling is descriptive.

Recreate the 313 affected early P6 exits from 2024. Compare recovery
and loss against other changed, graded exits. Test pre-existing
own-book features at the proposed early sale (last completed hour)
on all locally available mapped histories. One ridge score with
fixed penalty 100 on observations resolved before 2025, upper
third of training scores predicts early. Compare selected to
remaining in 2025 and 2026, show counts and effect of keeping
original P6 instead of early sale. Missing and partial coverage
UNKNOWN. Do not use this diagnostic to change admissions.

## Evidence and BTC incident, December 22

Run files/audit_p6_exit_pair.py then files/audit_p6_rescue.py.
.runtime/p6_exit_pair contains paths, paired.csv and book.csv.
GPT B matches prior P6 and QVK exactly. Across 659 archived series
there are 24,684 P6, 54,856 B, 42,939 D and 618 QVK starts.
The original D benchmark changes under the clipped index convention.
Only P6 meets the directional test with Claude B against GPT B.
From 2024 cycles are 465 vs 446 on P6, 921 vs 1046 on B, 1014
vs 1190 on D and 18 vs 20 on QVK. Each corresponding nominal 95%
monthly paired net interval includes zero. P6 mean retention rose
45.43 to 52.74 percent but pooled declined 44.03 to 41.78 percent.
Claude parallel also has 465 cycles, so an exclusive ratchet effect
is unsupported. UNKNOWN for durable economic improvement.

The available own-book snapshot covers 129/313 early exits and
1974/4443 other exits. In 2025, 33/397 selected vs 40/855 rest
were early, with mean incremental benefit of waiting +0.042 vs
-0.720 percentage points. In 2026 only 110/1584 have data, 1/22
vs 7/88 early. UNKNOWN. Group labels are known retrospectively.

Separate BTC incident check. Candidate inferred after looking at
December 22, not an alert rule. Two consecutive up minutes each
with at least 3x preceding 60-minute median BTC volume and at least
80 percent taker buying. Within 0-4 minutes of second minute close,
require close above previous 60 highs. Use only contiguous minute
history and fills on next open. Compare two-hour changes, maximum
high and fixed 15 bp per side. Show counts, no predictive claim.
Run files/audit_btc_watch.py on cached chronological Binance BTCUSDT
1m archives, six columns (UTC ms, open, high, close, volume, taker
buy volume). No production action or restart as part of diagnosis.
