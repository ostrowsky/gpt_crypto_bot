# Binance Spot Demo learning trades

The initial collection policy is a protected BTCUSDT execution sample at the
existing 15-minute feature resolution. BTCUSDT has a registered maximum-history
reference replay in this application. The cohort measures fills, fees and
execution outcomes. A timely fill is not evidence of portfolio alpha.

* LT-01. A separate command, `python -m binance_demo_bot.learning_trading`,
  checks eligibility by default. `--admit` registers one immutable 24-hour
  collection ticket from current signed Demo observations. `--run` consumes
  that ticket. Neither restarts nor a missing/expired ticket renew authority.
  Record the account identity, original opening, legacy journal tip, version,
  start, expiry and risk carried into the collection. Store all new records in
  the application's learning-trading directory. No champion or real-account
  authority is conferred.
* LT-02. Acquire the original executor's OS writer lease throughout admission
  and execution. Verify the expired pilot's chain, original binding and latest
  phase. Preserve unresolved actions and reserve the unknown BUY's full quote
  debit and position slot. Unknown protection/sale or uncertain size also
  blocks entry. Do not infer rejection from an empty exchange response.
  Use native fills belonging to the original symbol/order keys and exact
  free/locked balances when registering. Decline unknown ownership, open orders,
  inadequate cash, unverified features/history, and missing or damaged state.
  No external statement is an input to this mode.
* LT-03. Reuse the technical order state machine and pinned Demo transport:
  one owned position, 30 USDT order, 100 USDT original budget, 32 USDT gross
  exposure including carry, 2 USDT dust, 1 USDT loss and drawdown stop. Retain
  original attempts against the first cohort's eight-attempt allowance. Mark
  carried inventory at current quotes, retain prior equity peak, and test limits
  before a new BUY. Require fresh account/quote, private stream, order
  permission, closed-bar features and a durable decision before sending.
  Replay the existing technical policy over its full registered history.
* LT-04. Distinct order IDs, native protective OCO, owned exits and query-only
  recovery survive restart. Expiry or a stop-entries marker prevents new BUYs;
  the runner still services an existing position. A single journal contains
  both ticket and order transitions; an existing journal without a ticket is
  never permission to initialize a replacement.
* LT-05. A closed sample records the policy, admission ID, decision-time
  features, timestamps, actual fees and unique fills for that cycle only.
  Keep previous cycles' executions out of its counts. Publish the existing
  learning handoff for mature ACTUAL_DEMO observations separately; daily
  objective eligibility and model promotion stay false. Technical qualification
  uses synthetic full-cycle tests before any opt-in Demo rollout.

## Operator interface

From `apps/binance_demo_bot` run the following commands with the app's own
Python environment. The first two commands do not submit orders.

```powershell
.\.venv\Scripts\python.exe -m binance_demo_bot.learning_trading --check
.\.venv\Scripts\python.exe -m binance_demo_bot.learning_trading --admit
.\.venv\Scripts\python.exe -m binance_demo_bot.learning_trading --run
```

Check and admission reproduce the BTCUSDT reference from the full locally
registered archive and compare it with the stored replay. Its fee/slippage
assumptions and October cutoff belong to the historical reference. The
60-second first protected trade is an execution probe. Subsequent holds
last up to 15 minutes. A replay is never a realized learning outcome.

The check reports local blockers. Admission additionally checks the signed
account, orders, order lists, fills, cash and marked carry before writing
the ticket. The shared pilot writer lock prevents an overlapping executor.
Starting an existing admitted cohort supervises protection and exits after
revocation. To stop entries, create `.runtime/learning-trading/stop-entries`
and let the worker supervise its owned position. An expired ticket has no
automatic renewal. Review files, the ticket journal, worker status, outcomes
and learning handoff live under `.runtime/learning-trading/`.
With `--run --once` the worker stops after its first flat cycle. If it has
started a position or has an uncertain action it continues supervising it.
