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

* LT-06. For the dedicated Spot Demo account, qualify **present inventory**
  separately from the historical disposition of the October 1000SATSUSDT
  MARKET BUY. This applies only to the pinned buy-5 client order ID, the
  original expired pilot in BUY recovery, with one unresolved action and
  five inherited attempts. The old journal and its 30 USDT reservation remain
  intact. A different, absent or inconsistent source cannot qualify.
  Under the shared writer lock require two signed reads of the same account
  with an explicit zero free and locked 1000SATS balance, no locked assets
  and empty global open order and list results. Require agreement of all
  balances, complete per-symbol trade tails from zero, exact known fill
  identities and amounts with fees, and conservation from the original opening.
  Use a positive history control from an owned filled order in the original
  execution window and check that window for the unresolved symbol. Any
  returned legacy order on this symbol goes to query recovery. Bind timed
  source references for both account observations, order and fill histories
  and the unchanged parent tip into the ticket. Historical disposition stays
  UNKNOWN. Expiry must predate the review by at least a day. No legacy request
  is replayed. Only this cohort may use the freshly reconciled economic
  exposure, including carry and prior equity peak, within 32 USDT gross,
  a single position, existing order size and five prior attempts.
  Recheck zero legacy inventory, global outstanding orders, account identity
  and all expected balances immediately before each new BUY. Revalidate the
  ticket and parent journal at process startup. Disagreement fails closed.
  This assumes signed Spot account and open-order reads reflect settled
  exchange state on this exclusively managed account. It establishes an
  as-of inventory observation, not global history completeness or daily PnL.
  Existing stop-entries revokes qualification and preserves supervision of exits.

* LT-07. For an owned BTCUSDT BUY measure unprotected exposure from the earliest
  confirmed exchange fill to exchange activation of the owned SELL OCO. Require
  the fill set to match the acquired order, the two accepted protective legs
  and their order IDs, and the owned OCO to be verified. Negative, missing,
  inconsistent, or unbound times mean UNKNOWN and block further entries.
  A duration above 10,000 ms blocks further entries. Preserve the separate
  elapsed time from decision to confirmation and supervise protection and exits
  after a timing failure. The previous pilot timer remains the default for other modes.
* LT-08. An explicit one-time timer requalification may continue the **same**
  learning ticket, closing journal and cohort after the single first cycle
  closed with private delivery matched. It is eligible only for the deployed
  pre-fix code, an isolated timer stop with no later entry, the original
  unexpired admission and unchanged parent, complete known ACKs and native
  fills and protective acceptance proving LT-07 PASS. Reconcile signed current
  balances and all open orders against the same opening and owned fills,
  shared exposure, attempt and drawdown limits. Keep the original expiration,
  previous stop record, original source, cadence, high-water marks, outcomes
  and IDs. Append a single qualification record for the exact new code and
  current cycle. Do not clear other stops. Repeated invocations and a crash
  during qualification cannot authorize an additional reset. Acquire the
  shared executor lease before qualifying; verify runner identity/flat state
  before stopping the previous process. On restart honor stop-entries,
  elapsed time and a later protection breach. Maximum-history replay and
  frozen technical policy remain required. Report separately actual entries,
  local observation latency, exchange fill-to-protection latency, fills and
  handoff eligibility. The regular three-hour cadence still applies.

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
For the LT-08 timer incident, stop the verified flat old worker and run
`python -m binance_demo_bot.learning_trading --requalify` from the application
environment. Verify the emitted timing proof, then use the usual `--run`.
The existing journal is the authoritative record of the qualification.
