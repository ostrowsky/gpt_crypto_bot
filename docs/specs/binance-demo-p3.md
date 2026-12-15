# P3 — Bybit Spot → Binance Spot, screening only

Frozen 2026-12-15 before return inspection. Independent of E4/H04. Public data
only, no accounts, trading, model selection or promotion. Test BTCUSDT,
SOLUSDT, ADAUSDT (different expected activity), UTC Dec 12–14 2026. No
date/symbol substitution. Three-day rejection pilot, not maximum-history
validation. Save hashes, clock samples, raw live feed and observations locally.

P3-1. Parse Bybit public spot trades and Binance spot aggTrades with explicit
epoch units. Validate dates, positive finite prices, monotonic time (stable
sort if needed). Every UTC second t use last trade strictly before t and
t−1s, each younger than or equal to two seconds, both venues. Event when
Bybit one-second simple return ≥2 bp and exceeds Binance by ≥2 bp.
First per symbol per 61 seconds, reset daily. Never select on future data.
Report eligible seconds and missing outcomes. No interpolation across gaps.

P3-2. At 1/5/30/60 s from entry measure Binance last trade return as of
each boundary, same freshness cap. Zero delay and conservative delayed
scenario using measured p95 Bybit message age plus p95 warm Binance
public time round trip, rounded up in ms (floor zero for negative ages).
Before measuring returns, clarify age as host receipt plus median warm
Bybit clock offset minus exchange trade time. Midpoint assumes symmetry.
Record exchange minus host clock midpoint and RTT before capture.
This is a latency proxy, not historical arrival or order latency.
Historical trade marks do not represent bid/ask. Separate 180 s WebSocket
sample using local receipt timestamps for both trade streams and Binance
bookTicker. On identical triggers use first valid ask at/after simulated
order arrival then first bid at/after exit target within 2 s (entry delay
only Binance RTT as Bybit delivery already included). No extrapolation,
no size/queue guarantee. Missing clocks/feed or sparse quotes → disclose.

P3-3. Report per day/pair, pooled by event and per horizon count, mean
gross bp, positive count and historical mark minus 15/22 bp all-in cost
scenarios, cash zero. Live spread included, do not double subtract it.
Heuristic STOP only if every zero-delay cell (pair × horizon) has ≥30
observations across all three days, ≥80% outcome coverage and mean <15 bp.
Otherwise INCONCLUSIVE. Never approve on pilot. Before any larger download
estimate planning days using independent daily pooled means, 80% power,
one-sided 5% / 4, 5 bp excess beyond costs, normal approximation, ≥3 days.
Three days cannot establish independence or stable variance. No daily PnL.
Any further validation requires maximum history and new forward data.
