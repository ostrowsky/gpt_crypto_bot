# EXP-F01 · 2026-12-15 · simulation only

Before PnL. Prior exposed H04 spot D−B −63.2 bp on 68% matched coverage,
E4 filter failure, Claude H-A leader shorts, H-B and XSF failures disclosed.
No untouched holdout, retraining, orders, account access, promotion or tuning.
Question: does a low frozen QueryRMSE score within high volatility generate
positive daily USDT after perpetual costs and beat a simple growth short?

F01-A. Read Claude history_bh (2020–22), perp_history and funding (2023
through last full UTC day 2026-10-21) read-only. Fixed intersection period
with H04, 2020-01-01 inclusive, 2026-10-22 exclusive. All 797 spot names.
Use mapped USDT perpetual (including multipliers), no current status filter.
Supplement missing mapped files with Binance monthly 15m and funding archives
for exact spot tickers found in paginated catalog for that era. Reject
ambiguous double mapping. Hash inputs, disclose missing files, ticker reuse,
survivorship and incomplete historical listings. No inference beyond archive.
Use frozen H04 held-out fold QueryRMSE only, 8 causal inputs, no labels.
UTC 00/04/08/12/16/20 each day. Volatility top floor(N/10) and Query bottom
floor(N/10) over original spot cross-section, stable ties by symbol ID.
D is intersection, B is high volatility outside D. Simple comparator uses
top growth over past 24h instead of bottom Query. No future availability check.

F01-B. Prior four closed 15m perp bars per leg, all present, low × volume
≥ 25000 USDT each and ≥ 250000 total (conservative turnover proxy).
Recent funding observation within 8h strictly before decision. Short most
extreme eligible D with a match. Long closest eligible B by squared distance
of percentile ranks of spot volatility, past 24h growth, spot turnover and
age since first H04 row. Max gap 0.20 on each dimension. No match = cash.
Record eligible counts, pairs and rejected coverage, no future replacements.
Entry next 15m open, hold 4/12/24/48h, separate fixed sleeves. Starting
10000 USDT per strategy, 50% total gross target split equally into h/4
staggered slots, equal dollars per leg, no compounding. Dollar neutral at
entry only. No new entries whose exit reaches archive cut. Independent
tickets, no netting discounts. Check 15m path and positive volume at fills.
Record fills exceeding 1% of bar turnover. Missing path, funding not
bracketed by prints ≤8h+1min apart, or unknown execution → affected days
UNKNOWN. No carrying last prices. Record adverse ≥90% leg excursions as
margin warnings. Empty spot cross-section is an unavailable signal and
censors all days of that potential ticket. Observed N<10 has no decile.
Use calendar-aligned legs and record all
margin warnings, no exchange liquidation claim. Endpoints use fixed quantity
open-to-open PnL, funding in [entry,exit) signed short receives positive,
mark proxy bar open at payment. Nominal settlement tick convention.
Costs 5 bp fee + 5 bp spread/slippage per fill, stress 20 bp total per
fill, charged on both actual notionals. No fee discount. Mark UTC days
at midnight. Cash=0, random sign orientation same tickets has expected
zero gross, pays average costs. Report year, phase, gross, funding, net,
active days, positive days, drawdown on complete segments, missed outcomes.

F01-C. Common complete UTC days across both books per horizon, nonoverlapping
14-day blocks anchored Jan 1 2020, discard incomplete blocks for inference,
retain full history ledger. Four joint daily contrasts: net vs cash, stress
vs cash, net vs simple and vs random sign. Joint bootstrap 19999 seed 27011,
percentile 95%, centered upper-tail p +1, max p then Holm over horizons.
Show 28/56 day sensitivity. Below 30 complete 14d blocks inconclusive.
Bonferroni one-sided upper across 16 contrasts below zero rejects the
joint requirement on observed blocks. Even positive results allow only
future verification, conditional on complete paired economic paths,
no capacity/margin flags, positive recent 2026 net and positive 28/56
lower bounds. Never claim daily profit from an event or incomplete ledger.
Preserve logs and hashes locally. Tests before implementation.
