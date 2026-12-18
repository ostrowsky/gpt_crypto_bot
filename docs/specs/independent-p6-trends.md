# Independent GPT trends and Binance capital

2026-12-18. Supersedes the combined goal in the Scout specification.
TH-01 through TH-12. The two applications must run independently.

* GPT-1. gpt_crypto_bot detects and follows P6 trends across its entire
  watchlist. Every 4h opening processes the previous closed bar and
  current open only. Use the exact swing-progression P6 UP clock,
  12h confirmation, per-symbol proposal cooldown and P6 exits. No
  portfolio, rank, cash, reservation, legacy position or Binance Demo
  state is an input. A new confirmed signal never evicts an older one.
  Continue tracking removed symbols until pending and active tracks
  resolve, without new watches on those symbols.
* GPT-2. Persist per-symbol cursor, warmup state, pending watches,
  all open signals and recent events atomically in files/.runtime.
  Recover after restart, suppress duplicate bars and bootstrap pushes.
  At startup replay up to 1,000 four-hour bars per symbol. Do not
  manufacture exits during data loss. Preserve state on failed fetches,
  flag stale results and retry. A non-recoverable history gap ends
  continuity as UNKNOWN and requires warmup on the new segment.
* GPT-3. Expose /trends, /trends TRX and opt-in /trends on or off
  per chat, including persisted subscriptions. Show pending and
  confirmed tracks, unresolved data, price and UTC times. Paginate
  without clipping by portfolio size. Push fresh changes only to
  opted-in chats. Informational signals only. No historical floods,
  orders, BUY/SELL changes or new sender credentials. The old bounded
  portfolio and /positions remain a separate legacy simulation.
* BIN-1. The isolated Binance Demo application owns its own candidate
  admission, reservations, budget, limits, ledger and execution. No
  orders, imports, shared signals, secrets or state across applications.
  Confirm existing isolation and budget tests. No changes to trading
  policy or Binance runtime.
* VAL-1. Compare every watch, confirmed entry and exit with frozen
  UP/P6 on maximum history from swing-allocation, per contiguous
  segment and both cohorts. Count unknowns separately. Fail on any
  mismatch. Use this replay to verify timing, never to claim profit
  or independent forward performance. Verify restart, incomplete
  candles, missing data, over ten symbols and no portfolio dependency.
* Release. Enable informational tracking in the Telegram process.
  Verify first on a local copy with synthetic delivery and real
  historical data. Do not restart workers or send test notifications.
  Roll back with P6_TRACKING_ENABLED=False and restart. Keep old
  records separate. Validate forward coverage, timeliness and
  duplicates before any wider notification or trading use.

## Rollback and canary

For the first forward canary, observe two consecutive 4h opens with
no subscriptions. Compare the stored cursor, active IDs and exit
clock to a local rerun, including one retry of each completed open.
Check missing symbols and require zero duplicated events. Verify
subscription delivery in an opted-in test chat before expanding.
On stale results, repeated unexpected messages or worker contention
set P6_TRACKING_ENABLED to False and restart the Telegram process.
Keep the snapshot for diagnosis. The existing /positions simulation
and independent Binance worker require no rollback.

## Evidence on 2026-12-18

Run pyembed/python.exe -B files/audit_p6_trends.py. On the frozen
2017-08-17 to 2026-12-16 combined archive, 659 eligible symbols,
71,346 watches, all 24,684 confirmed entries and their exit times
or unresolved status matched exactly. Of 24,244 labelled entries
3,655 unique trends were entered early and 701 completed the strict
cycle. The other 440 entries are ungraded. Unequal histories, missing
bars and prior reuse preclude a new holdout claim.

In a separate local startup simulation at 2026-12-16 16:00 UTC, 91
of 103 configured symbols had current data, 12 were unavailable,
15 confirmed tracks and four watches were visible. TRX confirmed at
2026-12-06 16:00 UTC. This tests the finite bootstrap and display,
not current connectivity. A cold start can miss trends originating
before the bootstrap or during warmup. Notifications are best effort,
without retroactive pushes. Local command smoke used a mock sender.
Binance Demo isolation and learning tests passed unchanged (10+22).
