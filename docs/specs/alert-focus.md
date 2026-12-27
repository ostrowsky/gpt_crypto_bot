# Production notification focus, 2026-12-27

Telegram presentation only. Preserve scoring, entry, exit, virtual positions,
capacity observations, P6 4h, trace logs and Binance isolation. No new model
admissions. Prior evidence in p6-broad27: joint variants worsened cycle
precision. Reduce competing directions; this is not a profitability claim.

Pin the single locally verified working destination in both subscriber stores.
Reject other incoming chats before state changes while pinned. Drop the 12
nontrading symbols from the active and fallback lists after checking open
positions. Keep existing P6 subscription and manual commands for the owner.
V1 and agent 15m/1h entries and repeats are observations. Share a four-hour
rolling per-symbol Telegram cooldown across processes. Record which duplicate
source/timeframe was muted and omit only its matching close. Keep all legacy
closes and unmatched exits. Never claim delivery on suppression or failure.
Release a failed reservation. Never block P6, portfolio overflow notices or
service messages. Hide blocked-score and soft-block teasers in focused mode.
Use local SQLite, recover on restart, default to visible observations on ledger
failure. No chat identifiers in the repository. Verify live process uniqueness,
startup receipt, watchlist and P6 freshness; simulated notifications in tests.
Rollback: switch FOCUSED_ALERTS_ENABLED off and restart both for original
messaging. Destination pin is independent; restore backed up subscriber files
only if explicitly requested. Restore watchlist from prior revision if needed.

Maximum history evidence is the existing p6-broad27 audit. This change
does not relax any trading gate. Canary is one pinned chat. Check the startup
receipt and first scan for both workers. Roll back focus on delivery failures.

## Main portfolio restart safety

All eight exit paths including rotation must atomically replace the open
snapshot before sending, logging the exit or awaiting label updates. Only
the current position object can commit once. On write failure keep the
position and defer notification. Preserve the later save for canary outcome
finalization. A crash after commit may lose a notification. Never replay a
committed close on startup. No change to trading criteria or maximum history
requirements. Canary check one restart against open symbols and exit counts.
Rollback by reverting the source change while retaining the latest snapshot.

Both /positions and the portfolio button use one fresh unified snapshot for
text and both keyboard counters. Deduplicate by symbol, include fresh agent
positions and apply the display limit. A previous higher count or cached
message must never override a smaller current portfolio, including zero.
