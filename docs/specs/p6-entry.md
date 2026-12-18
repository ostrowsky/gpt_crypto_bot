# P6 entry quality and missed trends

Offline protocol dated 2026-12-18, TH-01 to TH-12. Run
pyembed/python.exe -B files/audit_p6_entry.py after p6-crest.
All 659 eligible pairs on the maximum frozen OHLC and volume
history, no capital, slots, trading or messaging. Stop the runner
for rollback. Live use requires a separate switch and a forward
canary on actual candidates. Historical periods have all been seen.

## Frozen rules and 32 combinations

Reference stream is the original independent P6 confirmed BUY.
Base exit is the simple crest extension plus first zone. Also
report original P6 and crest ABCD with no new filters. Preserve
the existing cooldown on the original stream. Enter next open from
closed features. A, B and C change the entry stream. D and E can
only change sales. Shared fitting never uses the future decision.

* A. Forecast first-third entry vs all other resolved signals. Keep
  probability >=20%, the prior review target. Include the position
  relative to the current directional low, pre-buy high, minimum rise
  needed for an early entry, low age, SD, ATR, multiple momentum
  horizons, volume, candle structure and source.
* B. Complement P6 with the first orderly recovery per running low,
  2 to 12 bars from that low, 0.25 to 1 daily SD gain, two higher
  lows and close above the previous three closes. Skip a new trigger
  within 24h of any already emitted raw candidate on that symbol.
  Do not suppress later P6 entries. Use no future P6 timestamp.
  Report how many missed peaks are recovered, unique and repeat hits.
* C. Learn the probability of being early on a leg with >=30%
  remaining to peak. Flag the upper training quartile within source
  (P6 or B). C alone selects those flags. A+C retains the union,
  testing whether long moves excluded by A can be recovered.
  Evaluate >=30% and >=60% outcomes separately, also before selection.
* D. Compare simple vs prior ABCD on identical buys, including the
  prior 218 vs 191 unique wins. At the first zone open where simple
  sells but ABCD would still hold, use ridge logistic discrimination
  of ABCD-only vs simple-only historical wins. Include first-zone
  features, no final peak or future sale. Hold for ABCD if probability
  >=0.5. Fall back to simple. Train from original P6 only.
* E. For a large-move flag, once a zone sale fires with current gain
  below 30%, allow one extension for up to 72h. Sell at the first
  close reaching 30%, a decline of 1 entry SD from the high, or
  break-even, whichever comes first. Never delay an underwater
  signal, a stop without a qualifying zone, or an already breached
  guard. E uses D's decision when combined. No second extension.

A and C use fixed CatBoost classifiers (depth 5, 120 iterations,
learning rate 0.06, L2 5, seed 20261218) on the same raw union.
Use expanding annual prior data, at least 500 resolved rows and
20 per class. D requires 60 disagreements and 10 per class. Freeze
fits at Jan 2024. Require swing reset and, for D, both observed
exits before training. Missing A/C scores do not pass a filter.
Pooled pre-fit periods still count in baseline and coverage. Keep
pre-2024 separate from 2024-25 and 2026, also show continuous 2024+.
Slice full streams by entry time. Censor grades and sales at period
boundaries without resetting indicators, discarding missing data or
selecting on future availability.

## Evaluation and gates

Use the original finalized 4-day, 8%, 4-SD legs with a 2.5 SD reset.
Primary precision = early tickets / resolved entry labels, independent
of exit. Count distinct captured symbol/peak keys, false entries,
duplicates, unknowns, coverage, new and lost peaks. For filters compare
matched counts on same month and source without replacement. Require
>=20% precision above baseline and control, >=90% of baseline unique
early count and >=100 known in both 2024-25 and 2026 for the main
entry stream. A high precision subset may instead be a priority tag.
For B alone require more unique early legs and no drop in precision
in both periods. A separate high-precision subset never erases the
full-stream result. Report paired monthly uncertainty on precision.

Full cycle requires a profitable sale within 24h of closing peak
retaining >=80% of the bottom-to-peak rise. Require increased cycles
and no drop in median captured fraction among commonly executed early
signals in both late windows for an exit change. Report net returns
after 15 bp per side only on executable opens. Missing sales do not
become zeros. No portfolio claims. Compare all combinations without
using the later windows for threshold adjustment or claiming a fresh
holdout.


## Evidence on 2026-12-18

Research selection FAIL, no change to GPT signals or Binance capital.
Replay uses all 659 archived pairs from 2017-08-17 04:00 to the
exclusive boundary 2026-12-16 20:00 UTC, with gaps and warm-up.
The 554 shorter histories end by Nov 4. 647 pairs produced P6 buys,
658 produced P6 or B. MRNABUSDT had neither. All pairs are counted.
15,027 completed legs. The full history contains pre-fit periods.
The late periods have previously been examined and are diagnostic.
No independent confirmation, orders, alerts or portfolio PnL.

| Rule | Full early / known | Unique | Cycles | 2024-25 early / known | 2026 early / known |
| --- | --- | --- | --- | --- | --- |
| simple | 3776/24326 | 3657 | 1033 | 1480/10004 | 657/4889 |
| A | 1555/7834 | 1551 | 415 | 737/3646 | 419/2235 |
| B | 10270/78714 | 8058 | 2368 | 3973/32466 | 1761/15601 |
| C | 694/4203 | 681 | 192 | 323/2168 | 95/732 |
| D | 3776/24326 | 3657 | 1084 | 1480/10004 | 657/4889 |
| E | 3776/24326 | 3657 | 977 | 1480/10004 | 657/4889 |
| AB | 2454/13427 | 2240 | 636 | 1026/5328 | 660/3886 |
| ABC | 3605/23499 | 3169 | 908 | 1603/10974 | 837/5773 |
| ABCDE | 3605/23499 | 3169 | 777 | 1603/10974 | 837/5773 |

The original 701 P6 cycles and 1060 prior crest ABCD cycles
reproduce. Of 24684 P6 tickets, 358 lack a finalized entry label.
Removing dependence on sale availability adds 82 labels and 2
unique early trends vs 3655 previously. B adds 54856 candidates
and recovers another 4401 unique peaks. 6969 remain missed.
Period-specific numbers use slices of the uninterrupted stream,
so earlier window restarts from p6-crest are not comparable.
A removed 2416 of 4232 non-early tickets in 2026 at the cost
of 224 of 643 unique early trends. Its gains in precision vs P6
were 5.42 and 5.31 percentage points, with descriptive paired
95% month bootstrap intervals [2.44, 9.17] and [1.70, 9.94]
(5000 resamples, no adjustment for multiple comparisons).
C enriched >=30% early tickets to 272/2168 and 58/732 vs
968/10004 and 304/4889 while losing most of the large moves.

Of 1033 simple and 1060 crest cycles, 842 were common. Comparing
the first successful ticket per exclusive peak, 36/191 simple-only
and 102/218 crest-only wins had >=30% left at entry. D used 186
resolved disagreements by Jan 2024. Late cycles rose from 370 to
393 and 199 to 216, but median fraction captured in 2026 fell
from 65.12% to 63.85% on 657 common early executions. E yielded
356 and 185 cycles. All 31 changes failed at least one gate.
Even though ABCDE gained 254 and lost 167 unique entries in
2026, its precision of 837/5773 was below target. The continuous
2024+ mean after costs was -1.70% on 16790 executed ABCDE sales
vs -0.83% on 14961 simple sales. Overlapping tickets cannot be
compounded. Unknown sales never receive a return.

## Exploratory checks after selection

A's largest importance scores include distance from the running
low, relative ATR and minimum required growth. These can encode
eligibility for the metric. On 2024+ A had 1201/5941 early vs
2197/14995 for P6 and 887.05/5947.79 expected with matched
monthly counts. Matching also on original P6 subtype, remaining
required rise in bins of 0.5 SD and daily SD in bins of 0.025
gave 1179.60/5945.32 expected. 5601/5976 selections were in
strata with alternatives. The expected counts use the exact
inclusion probability, with no independent test of the small gap.
At 4 and 7 days net positives were 2560/5950 and 2334/5900 vs
6505/14996 and 6077/14912 for P6. These additional diagnostics
did not influence thresholds or gates. Early classification alone
does not establish persistent growth.

Local outputs under .runtime/p6_entry_20261218 include fit.json,
gates.json, diagnostics.json, period summaries, matrix.csv,
pairs.csv and signals.csv. In signals.csv the last five fields
are net returns and the future outcomes are evaluation-only.
Review data by period, without summing overlapping windows.
