# Capacity-independent Telegram observations and minute replay

2026-12-22, TH-01 through TH-12. When the main monitor reaches
position or group capacity and no replacement occurs, publish a
clearly marked observation using the existing sender. Once per
symbol/timeframe/bar, independent of portfolio log throttling.
Do not count it as an executed BUY. Preserve other gates, ledger,
positions, cooldowns and Binance isolation. Enable the existing
P6 independent scanner. Respect opt-in per chat. Verify a Telegram
API acknowledgement with an explicitly marked service test, no
synthetic BUY. Roll back by disabling capacity alerts and P6 and
restarting this bot only. Check for one PID and a fresh snapshot.

Offline only. Reproduce the BTC minute rule on the frozen 659 names
from first Binance spot monthly archive through 2026-11 and daily
archives through Dec 21. No 15m substitutions. Require two rising
green minutes with >=3x prior 60-minute median volume and >=80%
taker buys individually. Close above prior 60 highs within 0..4
minutes from the second. Require contiguous 66 prior and 121
subsequent bars. Dedupe when prior qualifying event <=120 min ago.
Buy next open, sell 120 minutes later at open, 15 bp each side,
count >=3% and >=5% excursions. Empty and failed intervals unknown.
Use per-symbol checkpoints, never expose archives or event state
to Telegram. Report completed coverage only. No live impulse alerts.

Verification on Dec 23. Preserve all three explicitly requested
subscriptions. With two blocked chats, after both send paths fail
the broadcast must log failure and continue to other chats. Propagate
the same failure for P6 delivery. Never infer success from dispatch.
A service notice was accepted in one chat, Telegram denied two
with Forbidden. No bypass. 91 current trading pairs ready, 12 in
BREAK at the first scan. Previous delivery logs can have false ok.

## Rollback and canary

Set CAPACITY_WATCH_ALERTS and P6_TRACKING_ENABLED to False and
restart only the Telegram process on duplicate delivery, incorrect
classification or interference with monitoring. During the canary
verify current bar readiness and per-chat acknowledgements on the
authorized chats, check that occupied positions are not replaced by
an observation. Keep the maximum available historical replay offline.
It is a diagnostic for minute impulses, independent of legacy capacity.
Production BUY/SELL criteria and capital management remain unchanged.

Archive correction Dec 23. Some Binance monthly files repeat a block.
Sort by timestamp, collapse exact duplicates of the six inputs and
exclude conflicting minutes. The continuity guard excludes dependent
windows. Resume failed symbols from atomic checkpoints. Do not change
the impulse definition. Absent daily files are excluded, not flat
returns. A snapshot of previously complete months may end mid-listing.
