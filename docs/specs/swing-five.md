# Five multi-day entry hypotheses

Registered 2026-12-16 before inspecting variant returns. Offline diagnostic.

## Problem, scope and objective

The previous early classifier cost too many completed trends. Test the five
proposed mechanisms against the same frozen either_lock opportunity stream.
No changes to live orders, signals, gates, training or Telegram.

## Maximum history and timing

Use [swing cycle](swing-cycle-replay.md) and [start features](swing-start-features.md)
on the same 105 Binance spot pairs from 2017-08-17 until 2026-12-16 12 UTC.
Reset at 2024 and 2026. These are previously studied dates. Keep the same
breakout/regression WATCH stream and suppression during original positions.
All variants see only information through a closed 4h bar. BUY at next open.
Recompute the 3 ATR / 90% profit-lock exit from each actual fill. Exclude
unknown outcomes. Never bridge a price gap, missing measurement or split.

Use public spot klines, USD-M metrics and settled funding history. Cache
only required futures dates, including earlier archive days and recent
gaps. Exact contract mapping, including 1000 units for BONK, FLOKI and SHIB.
OI must be known at least five minutes before the trigger. Funding must be
strictly prior, at most 12h old. Compare each data-limited rule to the
original tickets on its own observed subset. Never infer zero from absence.

## Five fixed tests

1. Accumulation proxy. During the 24h immediately before the trigger bar,
   taker buy share of quote volume exceeds 52%, mean quote per trade exceeds
   the preceding six days and absolute close change is below one daily SD.
   This cannot identify whales. Also show buy pressure without the size test.
2. Futures positioning. Require OI rising over four hours and previous
   settled funding ≤1 bp per payment. Compare falling OI with the same cap.
   Show rising OI and the funding cap separately on matched observations.
   These signals do not identify which side opened a contract.
3. Recovery. At least 20 pairs available. Fraction above 25-day SMA was
   below half 24h ago, increased by ≥10 percentage points and a majority
   now has positive 24h return. Also show a broader synchronized turn using
   24h returns crossing from below half positive to ≥60% positive.
4. First pullback. Within 48h of WATCH require a setback ≥0.5 trigger ATR
   from the running high close, holding strictly above the prior 24h low.
   Buy on the first following up-close. Cancel on support loss.
5. WATCH then BUY. Within 24h require two consecutive closes above the
   WATCH close with the second higher. Cancel below the prior 24h low.
   Also test one subsequent higher close as a latency control.

Confirmation searches stop on the next original WATCH for that symbol.
Delay can discard a first-third entry. No credit for a WATCH alone.
Match each variant to the original stream with identical data eligibility.
No selection by test outcomes. Include TRX as an unresolved illustration.

## Acceptance, trade-offs and rollback

TH-01 through TH-12. Count new entries in the first third and unique full
cycles, requiring the same profitable ticket to exit within ±24h of peak
at ≥80% of the rise. Show counts per resolved ticket and per trend. Distinct
trends in a matched subset refer to those accessible at original early
signals. Compare all 10-slot, 10,000 USDT accounts against BTC and cash at
15 and 30 bp per side on the original 81-pair grid from 2024. Earlier
history uses the prior BTC-block diagnostic. Require higher full precision,
at least as many funded full cycles and positive equity above BTC at both
costs in both later windows. Fewer than 100 resolved variant tickets in
either window means insufficient evidence. Dataset membership, event-time
availability, publication latency and repeated testing limit inference.
Verification requires timing and gap tests, reference replay and scope
review. Any live use needs separate candidate replay and forward canary
evidence. Rollback by stopping this analysis.

## Verification and decision, 2026-12-16

Run `pyembed/python.exe files/audit_swing_five.py` with the prior swing
cycle input and `.runtime/swing_five_20261216/`. The local input receipt
`sources_sha256.json` covers compact spot kline rows (fields 0, 4, 5, 7,
8, 9, 10), local 5-minute OI observations and daily Binance USD-M metrics
archives, settlement pairs [timestamp, rate] and WATCH timestamps.
Use the adjacent discovery, validation, test and verdict JSON files for
denominators. All 1,263,975 spot candles aligned. Both OI and funding were
available on 19,390 of 25,753 original tickets starting 2020-10-09.
Controls reproduced all original window counts and later account results.

REJECT all eleven variants. Of 4,526 total trends, the baseline completed
440 cycles on 25,406 resolved tickets. Accumulation had 23/1,464, rising
OI with capped funding 166/9,769 versus 330/19,166 eligible control,
recovery 75/4,773, pullback 213/19,955 and two confirmations 193/12,066.
Recovery improved to 25/849 in 2026 but had 17/2,024 in validation versus
150/9,446 unfiltered. The broader turn reached 104/5,834 and 53/2,505,
but lost 45.37% and 63.42% of the respective 10,000 USDT accounts.
No rule delivered positive equity against both cash and BTC in both later
windows. The unfinished Dec 8 TRX case is illustrative only.
