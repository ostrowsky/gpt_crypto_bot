# Scout Optimization Spec

Objective updated 2026-12-18 Europe/Budapest

## Objective
gpt_crypto_bot prioritizes detection and independent tracking of multi-day trends across the watchlist. Measure first-third entries, profitable near-peak exits, unique complete cycles and unresolved signals. Portfolio capacity cannot suppress these observations. The independent Binance Demo bot owns limited-capital allocation and execution. See [the split contract](docs/specs/independent-p6-trends.md). The ten-position simulation and daily ranking below are legacy comparisons. Every production algorithm change must be backed by replay/backtest evidence before it is enabled.

## Delivery Discipline
- Non-trivial work is spec-first by default. Before implementation, create or update a feature spec under `docs/specs/` and register it in `docs/FEATURE_SPEC_INDEX.md`.
- The canonical process contract lives in `docs/specs/spec-first-workflow.md`.
- Observability-only and shadow-only work may ship before replay only when it does not alter BUY/SELL behavior and has an explicit verification plan.

## Primary Metrics
- `watchlist_top_bought`: count of watchlist top-N gainers that received a BUY.
- `early_captures`: bought top gainers with capture ratio >= 0.35.
- `false_positive_buys`: bought symbols that did not finish in watchlist top-N.
- `blocked_winners`: top gainers that were not bought but had explicit block events.
- `missed_reason_counts`: top missed symbols grouped by normalized blocker code.
- `blocked_reason_harm`: blocker-level missed opportunity from first block to day close.
- `trade_precision`: replay trades whose symbol is in final top-N divided by all replay trades.
- `capture_rate`: replay captured final top-N symbols divided by final top-N symbols.

## Metric Quality Requirements
- Entry timing must be measured directly, not inferred from count-only capture:
  - `capture_ratio_at_entry = remaining_move_after_entry / full_day_move`.
  - `entry_day_range_percentile = (entry_price - day_low) / (day_high - day_low)`.
  - `lead_time_to_final_top = day_close_time - first_alert_time`.
- Top-mover objective metrics must be split by action type:
  - BUY precision/recall affects portfolio risk and PnL.
  - WATCH precision/recall affects operator noise and should not be mixed with BUY quality.
  - Block diagnostics affect learning only and may be intentionally low precision.
- Exit quality must be measured with profit retention:
  - `exit_efficiency = realized_pnl / max_favorable_excursion` for winning trades.
  - `giveback_pct = max_favorable_excursion - realized_pnl`.
  - `reversal_delay_bars` from first weakening marker to actual exit.
- Cooldown quality must be measured as `cooldown_harm`: later valid candidates in the same symbol/day that would have improved PnL or top-mover capture.

## Data Sources
- Bot events: `files/bot_events.jsonl`.
- Market-agent events: `files/agent_events.jsonl`.
- Critic reports: `.runtime/reports/top_gainer_critic_*`.
- Replay engine: `files/replay_backtest.py`.
- Config gates: `files/config.py`.

## Current Production Decisions
- `ALIGNMENT_BUY_ENABLED=False`. Alignment remains context/diagnostic only. Replay on 2026-04-25..2026-04-29 rejected enabling it because total PnL worsened from -36.36% to -51.48%.
- `TOP_GAINER_SCORE_GATE_MIN_SCORE=34.0`. Replay confirmed this stronger gate preserves capture while cutting low-quality trades:
  - 4d: trades 375 -> 88, total PnL -36.36% -> -3.01%, capture@15 stayed 1.0.
  - 7d: trades 638 -> 176, total PnL -40.99% -> -7.59%, trade precision 0.2257 -> 0.2898, capture@15 stayed 1.0.
  - 30d replay ending 2026-05-01 16:03 UTC: score-gated production variant had 896 trades, +180.14% total PnL, 46.65% win rate, top15 recall 100%; baseline had 2575 trades, +29.99% total PnL, 37.13% win rate, top15 recall 100%. Keep the gate.
- Top-gainer critic must include both bot and agent logs, not only main bot events.
- Watch-only soft-block alerts are enabled, but they never open positions. Backtests rejected lowering the BUY score gate:
  - 4d current gate: 73 trades, +27.48% PnL, trade precision 45.21%, capture 100%.
  - 4d global 30: 134 trades, -7.73% PnL, precision 32.09%.
  - 7d current gate: 169 trades, +19.63% PnL, precision 33.14%, capture 100%.
  - 7d `impulse_speed=30`: 193 trades, -18.31% PnL; `impulse_speed=26`: 242 trades, -47.97% PnL.
  - Accepted alert-only rules from 2026-04-27..2026-04-29 sweeps: main `impulse_speed` score 30..34, agent RSI<=75 with vol_x>=3, agent disabled `impulse` with ADX>=15/RSI<=75/vol_x>=2, and agent daily range block <=20%.
- Agent entry quality gates were tightened on 2026-04-30 after 7d event-replay diagnostics:
  - `trend` now requires `AGENT_TREND_MIN_ADX=35.0`; single-filter replay improved total PnL by +27.12% with positive train/test deltas.
  - `4h_leader_watch` now requires strength confirmation in addition to the original 4h/local reclaim gates: `today_change >= 10.0%` and `vol_x >= 3.0`. The tested combo `trend ADX>=35 + 4h vol_x>=3 + 4h today>=10` improved replay by +59.47% with positive train/test deltas.
  - `strong_trend` remains unchanged because diagnostics showed it was the only clearly positive mode over the 7d event sample.

## 2026-05-01 Complex Mode Audit
Contradictions found:
- The objective says "early stable trend capture", but the production BUY layer correctly optimizes PnL/precision with score and chase gates. This can make valid-looking stable trends appear as "no signal". Do not solve this by weakening BUY gates; split BUY, WATCH, and diagnostic metrics.
- `ALIGNMENT` and `TREND_SURGE` detect smooth/early structure, but `ALIGNMENT_BUY_ENABLED=False` and the current top-gainer watch alert only covers `impulse_speed`. That is intentional after negative replay, but it creates a visibility gap for slow stable trends.
- The market agent uses symbol cooldown until the next local day after exits, while the main bot uses bar-count cooldown. This protects against churn but can block re-entry in continuing trends. It needs explicit `cooldown_harm` measurement before relaxation.
- 4h context is a ranking bonus and `4h_leader_watch` trigger with strict local confirmation, not a standalone BUY timeframe. This prevents late 4h chasing but means screenshots of 4h trends may not correspond to a live BUY.
- Unified portfolio display deduplicates for ranking, but main and agent can still hold the same symbol internally. Risk and exposure metrics should use symbol-level unified exposure, not raw file counts.

Backtested hypotheses:
- H1 stable trend watch-only mode, 30 complete local days, watchlist top15 objective:
  - Best broad MTF version (`stable_mtf_score26`) covered 59.78% of top15 pairs and caught 38.89% early, but precision was only 25.89% with 34.63 alerts/day.
  - Strict variants still produced 19-31 alerts/day with precision 27-31%.
  - Decision: reject as user-facing alert; keep as a possible offline diagnostic metric only.
- H2 score-gate near-miss watch expansion, 30 complete local days:
  - `all_30_34`: 1170 alerts, precision 27.26%, coverage 70.89%, 39.0 alerts/day.
  - `impulse_speed_33_34`: precision 42.52%, but only 12.0% coverage, weak median capture ratio, and later entries.
  - Quality-filtered variants were either still noisy or empty.
  - Decision: do not broaden live top-gainer watch alerts beyond the already accepted narrow rules.
- H3 exit/re-entry relaxation:
  - 7d weak-exit hold policies worsened total PnL versus current.
  - Profitable weak-exit re-entry brackets were negative after fees.
  - Decision: do not relax exits/cooldown without a new, narrower replay.

Implementation decision:
- No production runtime algorithm change is approved from the 2026-05-01 audit.
- Measurement-first implementation is approved before any new BUY/EXIT optimization.

## 2026-05-05 Metric-Only Instrumentation
Implemented metric-only fields in replay, top-gainer critic, and teacher payloads. No production BUY, EXIT, portfolio, or cooldown rule was changed.

Added fields:
- `capture_ratio_at_entry`: remaining same-day move at entry divided by full same-day move, clipped to 0..1.5. Higher means earlier/better capture.
- `lead_time_to_final_top_min`: minutes from entry to the local objective cutoff, currently 22:00 Europe/Budapest.
- `exit_efficiency`: realized PnL divided by max favorable excursion after entry. Values below 1 show profit left on the table.
- `giveback_pct`: max favorable excursion minus realized PnL.
- `cooldown_harm_pct`: positive forward move from a cooldown-blocked candidate that the bot could not re-enter.

Implemented in:
- `files/replay_backtest.py`: per-trade fields, aggregate summaries, examples, and run-level cooldown skip/harm counters.
- `files/top_gainer_critic.py`: daily top-gainer rows now show entry lead/capture, exit efficiency/giveback, and first cooldown harm.
- `files/critic_dataset.py`: teacher payload now exports the new metric-only fields for later supervised analysis.
- `files/bot.py`: version badge now uses static `BUILD_APPLIED_AT` application time.

ICP incident classification:
- Main bot sent `ICPUSDT` BUY on 2026-05-05 12:21 UTC / 14:21 Europe/Budapest at 2.500.
- Main bot exited on 2026-05-05 12:49 UTC / 14:49 Europe/Budapest after 2 bars at +0.68%, reason `rsi_divergence_momentum_weakens`.
- Later `ICPUSDT` candidates were blocked by `top_gainer_score_gate` in the main bot and by `symbol_cooldown` in the market agent.
- This is not a missing-signal case; it is an exit/cooldown continuation case. Future changes must prove lower `giveback_pct` and lower `cooldown_harm_pct` without hurting 30d PnL/capture.

## 2026-05-05 Signal Quality Evaluator Skill
Implemented repo-local skill `skills/signal-quality-evaluator`.

Role:
- Post-factum evaluator only. It reads already emitted BUY/SELL events and historical candles.
- It does not generate new signals, does not change live gates, and does not train models directly.
- It turns chart disputes into metrics: late entry, early exit, late exit, false-positive BUY, missed trend, trend capture, exit efficiency, and giveback.
- Automatic launch is handled by `files/rl_headless_worker.py`: once per local day for the previous day, default `00:15 Europe/Budapest`.
- Outputs are saved as `.runtime/reports/signal_quality_YYYY-MM-DD_final.json` and `.runtime/reports/signal_quality_YYYY-MM-DD_final.txt`; Telegram summary is controlled by `SIGNAL_QUALITY_EVALUATOR_TELEGRAM_REPORTS_ENABLED`.

Use it before optimization:
- Run evaluator for a day, 7d window, symbol, timeframe, or bot/agent source.
- Form one narrow hypothesis from the error class.
- Validate that hypothesis with `files/replay_backtest.py` before changing production.

Architecture decision:
- Keep scout/monitor/market-agent as live components.
- Keep replay/backtest as the production gate.
- The evaluator can gradually absorb overlapping critic diagnostics, but only after preserving the daily Telegram report contract.

## 2026-05-15 1m Wake-Up Scout
Problem:
- The bot must catch eventual daily top movers as early as possible, but the normal 15m BUY path intentionally waits for stronger confirmation.
- A direct 1m BUY path is too noisy for production; its value is earlier discovery, not immediate execution.

Validated hypotheses:
- 3d probe, `2026-05-12..2026-05-14`:
  - raw `1m` wake-up recall `97.78%` vs strict `15m` recall `75.56%`;
  - `1m` was earlier for `33/33` paired top movers, median lead advantage `818 min`;
  - raw `1m` precision was only `15.55%`, so it is rejected as a direct BUY trigger.
- 7d validation:
  - strict `15m`: recall `86.67%`, precision `20.18%`, median capture `0.51`, median lead `540 min`;
  - `wake_light15`: recall `88.57%`, precision `21.53%`, median capture `0.53`, median lead `600 min`;
  - combined mode: recall `90.48%`, precision `20.43%`, median capture `0.54`, median lead `600 min`.
- 30d validation:
  - strict `15m`: recall `84.00%`, precision `18.85%`, median capture `0.44`, median lead `555 min`;
  - `wake_light15`: recall `91.78%`, precision `20.04%`, median capture `0.47`, median lead `615 min`;
  - combined mode: recall `93.56%`, precision `19.31%`, median capture `0.47`, median lead `615 min`;
  - combined mode caught `43` additional final top movers and was earlier on `52.38%` of paired top-mover cases.

Production decision:
- Enable `wake_up_1m_light15_v1` as a separate scout layer, not as a BUY generator.
- Run it independently from normal discovery every `60s`.
- Let it accelerate symbol admission into the live shortlist and add a small ranking priority bonus.
- Persist shadow events for later evaluator/critic review before considering any stronger production use.

Implementation:
- `WAKEUP_SCOUT_*` config in `files/config.py`.
- Separate async wake-up task in `files/monitor.py`.
- `CoinReport` carries `wakeup_shadow`, `wakeup_ts`, and `wakeup_priority_bonus`.
- Applied release badge: `menu_build_v28`.

Required live checks:
- `wake-up scout scan complete` must appear in logs every active scan cycle.
- Shadow rows from `wake_up_1m_light15_v1` must be reviewed against:
  - final top-mover recall;
  - `capture_ratio_at_entry`;
  - `lead_time_to_final_top_min`;
  - false-positive rate;
  - conversion from wake-up shortlist admission into accepted BUY.
- Any future promotion from shortlist boost to stronger trading action must pass the normal replay gate first.

## Backtest Gate For Future Changes
1. Form one narrow hypothesis from critic metrics.
2. Always propose validating the hypothesis on the maximum available replay/backtest period before adoption. Treat shorter windows as debugging or triage only.
3. Run baseline vs variant on the maximum feasible period supported by the relevant replay engine and available local data. Also record the actual period used and why it is the maximum feasible period.
4. If a maximum-period run is too slow or blocked, do not silently fall back. Report the blocker, run the largest completed window as provisional evidence, and keep the hypothesis disabled/replay-only until the maximum-period gate completes.
5. Apply only if capture is not worse and at least one quality metric improves materially: total PnL, average PnL, precision, false positives, blocked-winner reduction, exit efficiency, giveback, or cooldown harm.
6. If results are mixed, keep the change disabled or replay-only.
7. After applying, run unit tests, compile touched modules, and restart bot/RL worker/market agent.

## 2026-05-16 Research Governance Layer

Implemented without changing BUY/SELL behavior:

- Added `docs/FEATURE_SPEC_INDEX.md` as the canonical map of objective-linked capabilities.
- Added diagnostic-only hypothesis queue generation:
  - `files/build_quality_hypotheses.py`
  - `.runtime/reports/quality_hypotheses_latest.{json,txt}`
- Added wake-up scout funnel reporting:
  - `files/report_wakeup_funnel.py`
  - `.runtime/reports/wakeup_funnel_latest.{json,txt}`
- Added `peak_risk_shadow` telemetry for profitable overextended positions:
  - config flags in `files/config.py`
  - event logger in `files/botlog.py`
  - live shadow capture in `files/monitor.py`

Governance rule:
- evaluator/scout findings may now become ranked hypotheses automatically;
- they still cannot mutate production behavior until a dedicated replay/backtest gate confirms the change.

## 2026-05-16 Trend-Start Research Mode

Problem confirmed on `ATOMUSDT`:
- live scout/shadow layers noticed the developing move before the external reference bot;
- the production BUY path still rejected it because the same-day top-gainer score was not yet mature enough.

Rejected implementation:
- a direct `impulse_speed` bypass conditioned on early structural strength;
- 30d replay rejected both broad and strict variants because they increased trade count materially and turned a positive baseline PnL negative.

Approved next step:
- research `trend_start` as a separate replay-only mode with its own contract and metrics;
- do not weaken `TOP_GAINER_SCORE_GATE_MIN_SCORE`;
- do not promote `trend_start` to live until it improves early capture without damaging 30d PnL/precision.

Detailed mode contract: `docs/specs/trend-start-mode.md`.

Implementation note:
- while building the replay-only mode, `files/replay_backtest.py` exposed a metric bug:
  `intraday_change_pct` was silently falling back to `0.0` for structured numpy arrays;
- this has been fixed before evaluating new profiles, so post-fix replay results supersede earlier
  top-gainer-gate conclusions that depended on the broken intraday metric.

First profile result:
- 7d: `302 -> 295` trades, PnL `-74.16% -> -90.82%`, capture stayed `100%`;
- 30d: `1618 -> 1592` trades, PnL `-259.00% -> -294.97%`, capture stayed `100%`;
- average capture ratio improved only marginally on 30d (`0.2268 -> 0.2319`).

Decision:
- reject the first `trend_start` profile;
- keep the mode replay-only;
- next profiles must be narrower and explicitly additive versus the corrected baseline.

## Near-Term Plan
1. Day 1: Done for requested metric-only fields: `capture_ratio_at_entry`, `lead_time_to_final_top_min`, `exit_efficiency`, `giveback_pct`, and `cooldown_harm_pct`.
2. Day 1-2: Build a daily trend-start audit table that lists first structural alert, first BUY, first block, and final top15 status per symbol/day.
3. Day 2: Re-test only narrow BUY bypasses that are conditioned on positive trend-start metrics and low cooldown harm; reject any variant that lowers 30d PnL or raises alerts/day materially.
4. Day 3: Add unified symbol-exposure diagnostics so duplicate main/agent positions are visible as one risk unit.
5. Day 3-4: Revisit exit optimization using `exit_efficiency` and `giveback_pct`, not weak-exit count alone.
