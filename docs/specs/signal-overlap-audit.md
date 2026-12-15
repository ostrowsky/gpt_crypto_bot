# Signal progress and overlap · 2026-12-15, pre-outcome research protocol

Offline only. Compare recorded entry events (not proof of delivery, fills
or position acceptance). No config changes or promotion. Both critics
have different denominators. All 471 GPT March entries also occur in Claude.
Use the longest full distinct calendar months plus available December on
local Binance Spot archive. UTC April 1 through Dec 9 2026 inclusive,
prices through Dec 10. No tuning or unseen holdout. Record event extract
and input hashes. Missing logs and unobserved alerts cannot be inferred.

S1: project / timestamp / symbol / mode / timeframe dedup. Evaluate GPT,
Claude, chronological union, and confirmation by a different bot on same
symbol within 60 minutes, at second signal only (one confirmation per
pair of events, latest opposite, consume both). Also separate trend family
(trend, strong_trend, alignment) per bot and joint confirmations involving
that family. Per strategy first signal then 4h per-symbol cooldown irrespective
of outcomes, including across modes. Compare modes descriptively.

S2: first Binance Spot 5m open strictly after logged time plus one bar.
No event-price fills. Require previous 12 contiguous bars, each quote volume
≥1000 USDT and total ≥60000. Positive quote volume at entry and exit and
continuous path. Same rule on BTC for simultaneous control. No future
filtering of decisions. Report unknown counts and 1/4/24h returns.
Primary persistent rise: net positive at ≥3 of 4 hourly marks including
hour 4, after 22bp per round trip. Also 40bp stress, positive rate,
median and mean. Compare against simultaneous BTC and chronological
union. Show Apr–Jun, Jul–Sep, Oct–Dec 9, mode counts and coverage.

S3: replay 4h holds per stream with 10 slots × 10 USDT, no compounding,
alphabetical tie break, no re-use of occupied slots. Capital 100 USDT,
reserve cost basis, skip if cash insufficient. Stop account at first
unpriced accepted ticket. No minimum-order/queue guarantees. Report
cash, simultaneous BTC on identical tickets, base and stress, closed
cash drawdown. Fixed exposure simulation, not original exits or account.
Report block uncertainty for daily realized PnL on complete common
entry calendar, incl zero days, circular 14d blocks, 19999 draws,
seed 27011; pair differences vs union. No certification (<30 disjoint
blocks). Freeze all negative findings; no inference of learning from
changes of market, logging, symbol mix or availability.

S4 exploratory amendment after seeing S2 losses and S3 unpriced tickets.
Keep S3 unchanged and explicitly label unavailable. For S4 only, across
all streams try the first positive-volume 5m bar from target through +30m
for entry and independently for exit 4h from that entry. No crossing
archive gaps. Unresolved accepted path still stops. Reserve slot from
scheduled time, release only at actual exit. First trade proxy, not
guaranteed executable. Keep original cooldown and eligibility. No ranking
by future availability. Same $100 account and costs. Additional diagnostic
for S2: fraction of all known persistent rises in union that also have
a confirmation for same symbol within the following hour from first log.
