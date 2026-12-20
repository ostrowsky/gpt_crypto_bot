# P6 and B external data

2026-12-20. TH-01 through TH-12. Offline, no change to Telegram,
agents, orders or capital policy. Stop the runners for rollback.
Any production proposal needs separate approval, forward recording,
a shadow canary and rollback. Historical periods have been inspected.
Run files/fetch_p6_external.py then files/audit_p6_external.py with
pyembed/python.exe -B. Local outputs in .runtime/p6_external_20261220.
Use the same maximum comparable frozen 659-pair P6/B ledger as tiers
(2017-08-17 to 2026-12-16). Include inactive symbols and all watches.
No slot or capital limits. Source availability differs by date.

## Protocol fixed before measuring outcomes

At the raw P6 confirmation or B trigger use the first actual open
and frozen timing simple crest exit with 15 bp each way. Keep raw
as a reference, also compare D as a separate entry policy. Use only
closed observations. Missing data never count as support or rejection.
Each of these five votes has one interpretation, no threshold search.

* S spot. Over the last four closed 4h bars require positive turnover,
  taker buy quote share above half in at least three bars and in
  aggregate. Verify spot price alignment to the input ledger.
* O open interest. Price up on the last closed bar and more contracts
  outstanding than at its start (5-minute USD-M data, last observation
  ten minutes before the entry). Separately show rising price with
  falling OI to expose the cost of excluding short covering.
* F funding. Latest actual USD-M payment strictly before entry within
  12 hours, rate <=0.0001 per payment. Check >0.0001 separately.
* L large participants. Top position long/short ratio rising during
  the same window and outperforming the relative change in all-account
  long/short ratio. These are different populations and units.
* W wallets. Every UTC month use last reported all-time profit strictly
  before month start (<=45 days old), positive and among top 200 of
  the public historical pool. Require complete retained fills starting
  before that month. Use only startPosition changes visible between
  consecutive observed fills strictly before entry, restricted to
  matching crypto tickers and compatible prices. Count at most one
  vote per account per coin over the prior 24h. Require >=2 distinct
  accounts increasing long exposure and more increases than reductions.
  No positive vote for covering shorts. Also measure observation support
  and distinguish one account from two. This lagged proxy misses final
  executions. Today's pool, retention, sampled PnL and unobserved linked
  addresses create selection bias. This arm remains exploratory.

Read the prior public Binance and Hyperliquid archives in the adjacent
Claude research workspace without modifying them. Supplement missing
Binance days and months from public archives. Document errors, dates,
ticker alignment, fields, source hashes and sparse coverage. Historical
event timestamps are proxies for publication times.

## Scoring

Report all 32 subsets on P6, B and union for full, pre-2024, 2024-25,
2026 and continuous 2024+. On complete rows of a subset label a strict
majority of votes as priority. Separately count unanimity and evaluate
a hypothetical veto only if all selected votes are available and none
support the entry. Keep all others, including missing, for this veto.
Report standard and unavailable cohorts separately. Also test majority
across available sources (>=2 observed), with explicit source counts.
Recompute at D's chosen opening for comparison where available.
Never imply a partial vote tests all five. Unknown grades and pending
sales stay out of the corresponding denominator.

Compare precision, net per sale, non-early economics, seven-day return,
distinct early peaks, >=30% and >=60% legs and full cycles. Compare
priority to random selection from covered entries with the same watch
month, source subtype and lag, using expected counts and paired monthly
bootstrap (5000 draws). Require >=100 priority sales, improved precision
and net with lower 95% bounds above zero vs matched control and no worse
non-early mean than eligible, separately in both late periods. Veto
requires higher precision, improved mean, no worse non-early result and
>=95% retention of each of the four original peak sets in each late
period. Keep the no-veto broad stream regardless. Distinguish insufficient
evidence from rejection. No new model selection or portfolio claims.

## Exploratory checks

After seeing sparse 24h counts (352 of 116988 openings with two
observable wallets), local-only outcomes and before the supplement
finished, add a 7-day sensitivity for W and SOFLW. Keep other rules
unchanged. W is measurable only with two different observable
addresses. Require last fill price within 10% of the last closed
spot bar after mapping k tokens, and no inference from future fills.
An observed address must have two reported start positions and
at least one new observation during the window. Count a change
in positive exposure, suppress multiple votes by the same account.
Use only the monthly cohort that could be ranked before entry.
The extended window is diagnostic only. Report SOFL on exactly
the five-source support too, since different coverage can hide
negative marginal contributions. Compare veto decisions against
the base in paired bootstrap months and surface small veto counts.
No changes to the original decision or deployment.

As a sensitivity to the common market direction, repeat the random
comparison matching the exact UTC purchase bar, subtype and lag.
Report how many selected candidates actually have an unselected
alternative in the same stratum. Treat singleton strata as fixed.
This is an additional diagnostic after preliminary local results.

## Frozen replay evidence, 2026-12-20

The input ledger contains 4,865,171 bars, 15,027 legs and 79,540
watches. All 659 pairs were included, 658 generated watches, 647 had
P6. The last observation differs by symbol. One pair (MRNABUSDT)
has no watch. These results cover the longest shared snapshot of
the earlier experiments. They do not update short or inactive series
to the end of the snapshot. The 116,988 distinct symbol-openings
include delayed alternatives and are not a signal count.

All 35,355 supplemental requests succeeded (5,020 spot archives,
28,529 metrics archives, 1,737 funding archives and 69 December
funding API responses). Check requests.tsv, local_manifest.json,
external_manifest.json and cohort.json in the run directory for
lineage and input hashes. SHA256 of external.npz in this run
is e943c70477d079724cdaee3c8609097aed00fa5f97775f3c0405f339f979de16.
Use the public trader inventory in .runtime/public_traders_20261220
and the prior P6 tiers artifacts. Raw aligned coverage starts
2017-10-19 for S (658 symbols), 2020-01-04 for F (473), 2020-09-04
for O (473) and L (471), 2023-11-09 for W (27). The wallet archive
has 9,475 profit series, 646 fill accounts and 583 complete retained
slices. Completeness of retained data cannot certify full history.

Raw union, full period. Precision and net are percentages, each
control refers to the column immediately before it. A cycle counts
a distinct peak. The full stream remains available without any veto.

| Source | Available | Selected | Early / graded | Precision | Control | Sold | Net | Control | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 79540 | 79540 | 10270 / 78714 | 13.05 | - | 78583 | -0.59 | - | 2368 |
| S | 79537 | 22622 | 3116 / 22359 | 13.94 | 13.14 | 22348 | -0.32 | -0.53 | 792 |
| O | 52539 | 20014 | 2496 / 19927 | 12.53 | 12.82 | 19889 | -1.08 | -0.99 | 624 |
| F | 55822 | 53852 | 6994 / 53517 | 13.07 | 12.76 | 53417 | -0.93 | -1.04 | 1523 |
| L | 47141 | 17352 | 2280 / 17267 | 13.20 | 13.04 | 17210 | -0.88 | -0.90 | 572 |
| W | 231 | 57 | 5 / 57 | 8.77 | 14.30 | 57 | -2.17 | -1.93 | 1 |
| SOFL | 47092 | 12252 | 1663 / 12192 | 13.64 | 12.97 | 12163 | -0.67 | -0.90 | 415 |
| SOFLW | 231 | 80 | 9 / 80 | 11.25 | 16.24 | 80 | -1.69 | -1.24 | 3 |
| partial | 55867 | 16206 | 2128 / 16099 | 13.22 | 12.55 | 16084 | -0.85 | -1.07 | 547 |

Raw union from 2024 through the common cutoff.

| Source | Available | Selected | Early / graded | Precision | Control | Sold | Net | Control | Cycles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 48467 | 48467 | 5873 / 48291 | 12.16 | - | 48064 | -1.34 | - | 1319 |
| S | 48467 | 14401 | 1894 / 14333 | 13.21 | 12.34 | 14272 | -1.05 | -1.29 | 483 |
| O | 39067 | 14698 | 1783 / 14652 | 12.17 | 12.46 | 14615 | -1.27 | -1.18 | 451 |
| F | 39878 | 38729 | 4762 / 38584 | 12.34 | 12.11 | 38449 | -1.37 | -1.45 | 1049 |
| L | 39064 | 14373 | 1722 / 14320 | 12.03 | 12.20 | 14269 | -1.48 | -1.37 | 450 |
| W | 228 | 57 | 5 / 57 | 8.77 | 14.30 | 57 | -2.17 | -1.93 | 1 |
| SOFL | 39061 | 10255 | 1294 / 10217 | 12.67 | 12.25 | 10190 | -1.24 | -1.32 | 334 |
| SOFLW | 228 | 78 | 9 / 78 | 11.54 | 16.66 | 78 | -1.57 | -1.11 | 3 |
| partial | 39878 | 10512 | 1328 / 10471 | 12.68 | 12.25 | 10441 | -1.20 | -1.31 | 347 |

Raw P6 had 24,684 watches (15.52% early, +0.14% net per sale),
B had 54,856 (11.94%, -0.92%). From 2024 P6 scored 14.65% and
-0.83%, B 11.04% and -1.57%. With S these become 15.34% and
-0.59% for P6, 11.93% and -1.33% for B. D alone had 42,939 entries
(19.39%, -0.15%) across history, 27,695 (18.52%, -0.90%) from
2024. D plus S scored 18.87% and -0.83% from 2024 and D plus all
five 17.39% and -1.51% on 69 sales.

For both raw and D union the priority gates across the 31 subsets
yield 15 FAIL and 16 UNKNOWN. Veto yields 23 FAIL and 8 UNKNOWN.
Neither diagnostic (partial or falling OI with price up) passes.
Neither P6 nor B alone has a passing priority rule. Only raw B
alone passes the mechanical veto test for SOF. It removes 285 sales
during 2024-25 and 13 in 2026. Combined since 2024 average net moves
from -1.571% to -1.541% (paired 95% change -0.001 to +0.075 pp).
It keeps 3,660 of 3,676 early peaks and 992 of 998 cycles. This
subgroup finding does not establish a reliable benefit.

Raw S from 2024 improves precision by 0.88 pp (95% monthly interval
+0.28 to +1.45) and net by 0.24 pp (+0.02 to +0.45) over its control.
Exact-bar differences are +0.45 pp (+0.06 to +0.82) and +0.17 pp
(+0.007 to +0.333), with alternatives for 13,297 of 14,401 entries.
In 2026 alone monthly differences include zero for both measures
(-0.81 to +1.34 and -0.06 to +0.55 pp). Requiring S would leave
only 1,684 of 4,584 early peaks and 483 of 1,319 cycles since 2024.

On the same 228 wallet-observable raw entries since 2024, SOFL
selected 55 (8 early, 3 cycles, -0.83%). SOFLW selected 78
(9 early, 3 cycles, -1.57%). With seven days, 667 are observable,
SOFLW selects 267 (13.48% vs 14.35% matched, -0.99% vs -0.95%).
For TRXUSDT on Dec 6, 2026 raw B at 08 UTC and P6 at 16 UTC
both had S and F, falling OI and missing W. D delayed B until
12 UTC when SOFL all supported entry. The early label remained
censored for all of these at cutoff despite known exits.

Every baseline matched the corresponding tiers metrics. These
historical comparisons share overlapping trades and inspected
windows. Intervals have no adjustment for multiple comparisons.
No live changes or demonstrated positive trading edge.
