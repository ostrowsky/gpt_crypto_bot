# Feature Spec Index

Last updated: 2026-10-10 Europe/Budapest

## Objective

The planned Binance Spot Demo program uses `daily_net_equity_pnl_v1`:
daily net account equity PnL in USDT after trading fees, under fixed risk and
capital constraints. It is an independent application in `apps/binance_demo_bot`,
with its own package, environment, state and lifecycle. Its specifications are
registered before implementation; existing application code/config/workers
are not modified or used as runtime dependencies.
See [the program and priority gates](specs/binance-demo-autonomous-trading-program.md).

Existing signal, WATCH and research capabilities retain their versioned scope:
earlier capture of same-day watchlist top movers with a single unified
10-position portfolio and profitable exits near trend reversal. Their prior
metrics, rejected results and approvals are not renamed as new demo profit evidence.

## Spec Catalog

| Capability | Status | Canonical spec / source | Primary metrics | Next gate |
|---|---|---|---|---|
| Background worker CPU and memory | performance-only trace index and scoped label serialization | `docs/specs/background-worker-resources.md` | semantic parity, bounded allocations, incremental decode count and CPU benchmark | focused regression and live worker canary; full Harness TH-11 remains FAIL |
| ML label writer CPU | performance-only scoped serialization; trading unchanged | `docs/specs/ml-label-writer-cpu.md` | semantic parity, atomicity, serialization count and synthetic CPU benchmark | verify main-bot restart and separate live CPU sample |
| Requested capacity/chase removal | preregistered research; live guards unchanged | `docs/specs/entry-protection-removal-audit.md` | four-arm maximum history, after-cost accounts and preserved violations | causal live parity and independent forward/risk validation before enablement |
| Binance Demo application isolation | P0-A kernel GREEN; full isolation pending | `docs/specs/binance-demo-application-isolation.md` | forbidden legacy access/control count, own environment/state, resource and ownership boundaries | validate remaining ISO-01..10 before exchange execution |
| Binance Demo autonomous daily-PnL program | foundations /868 app GREEN; independent balances MATCH 2/2; financial PENDING; all-market latency FAIL | `docs/specs/binance-demo-autonomous-trading-program.md` | daily net equity PnL, fixed-budget return, risk and evidence integrity | trading priority: certified cut/recovery, audited sender/risk/protection/reconcile; ORDER_SEND disabled |
| Binance Demo P0 financial contract | P0-A/B journal +C1/C2 opening and financial bridge GREEN; financial certification pending | `docs/specs/binance-demo-phase0-financial-contract.md` | full account equity/PnL, fees/flows, reconciliation, complete calendar days | classified flows/cut/delivery/ownership and FIN-01..12 before trading |
| Binance Demo ownership/opening manifest | implemented;39 focused /829 app GREEN; fresh capture PROVISIONAL | `docs/specs/binance-demo-account-opening-manifest.md` | dedicated-account attestation, whole-returned-inventory valuation, immutable provisional seed evidence | OPN-01..07; full midpoint valuation; no financial episode or order authority |
| Binance Demo financial account bridge | implemented;39 focused /868 app GREEN; actual balances MATCH 2/2, financial PENDING | `docs/specs/binance-demo-financial-account-bridge.md` | frozen opening ledger, source-backed fills and independent per-asset residuals, no invented PnL | FAC-01..07; actual fill importer not yet canary-qualified; cut/flows/delivery and OMS certification remain required |
| Binance Demo execution qualification pilot | initial BTC protected cycle verified; all-USDT extension preserves original budget | `docs/specs/binance-demo-execution-qualification-pilot.md` | bounded actual Demo execution, protected exposure, source-backed outcome export and honest learning readiness | PIL-01..08;30 USDT/order, one account-wide position, max8 attempts/original24h; financial PENDING, no profit-policy promotion |
| Binance Demo all-USDT universe | implemented;54 focused /986 app GREEN; live519/519 monitoring and protected non-BTC cycle verified | `docs/specs/binance-demo-all-usdt-universe.md` | all permitted USDT monitoring, composite ownership and shared portfolio execution/rate budgets | USD-01..06; preserve seed/limits/expiry; per-pair maximum-history gating, collection ongoing, NOT_TRAINED; no profit-policy promotion |
| Binance Demo financial/research integration | implemented;45 new /1031 app GREEN; actual4-fill/4-asset attribution MATCH | `docs/specs/binance-demo-financial-research-integration.md` | actual fill imports, whole-account attribution, causal shared-cash strategy research | FRI-01..06; original seed, full archive runner, daily financial PENDING, NOT_TRAINED; no policy promotion |
| Binance Demo transport recovery | implemented;21 focused /1069 app GREEN | `docs/specs/binance-demo-transport-recovery.md` | clock WAIT, private reader supervision, reviewed flat resume and honest status | TRN-01..04; unchanged clock/risk/expiry gates; no financial promotion |
| Binance Demo financial boundary observer | implemented;17 focused /1069 app GREEN | `docs/specs/binance-demo-financial-boundary-observer.md` | native before/after midnight evidence and explicit financial gaps | FBO-01..04; existing seed, GET-only finite observer, no daily PnL certification |
| Binance Demo P1 account adapter | P1-A/B/order-test /164 focused GREEN; signed REST/order-test/WSS control PASS; full P1 pending | `docs/specs/binance-demo-phase1-account-adapter.md` | signed-read and private-event evidence, account/key capabilities, freshness | human exclusivity registered; actual event delivery and certified cut/recovery/valuation pending; close gaps retained; ORDER_SEND disabled |
| Binance Demo TRADE validation | implemented;39 focused /790 app GREEN;2/2 source-version diagnostics PASS | `docs/specs/binance-demo-order-test-validation.md` | exact non-matching order-test acceptance, durable audit, scoped capability and single POST per call | VLD-01..08; default off;30s capability TTL; no order-send authority or profitability claim |
| Binance Demo P2 universe and market data | P2-A/B2 foundations / 260 focused GREEN; full-market stream latency FAIL | `docs/specs/binance-demo-phase2-universe-market-data.md` | all-permitted coverage, receipt clocks, conversion/valuation completeness | pinned SQLite/PASSIVE checkpoint and bounded bulk writes, durable latency guard, preparation reads, owned TLS reuse and common writer implemented; full-market latency remains FAIL; account/financial certification pending; execution disabled |
| Binance Demo P3 OMS and risk | P3-A local journal /39 focused GREEN; execution pending | `docs/specs/binance-demo-phase3-order-management-risk.md` | actual fills/reconcile, protected open exposure, duplicate/unknown sends and bounded recovery | P3-A durable intents then audited sender/protection/reconcile; D3-01..25 before automatic entries |
| Binance Demo P3-A durable intents | implemented; 39 focused /790 app GREEN; execution disabled | `docs/specs/binance-demo-p3a-durable-intents.md` | local arm reservations, idempotency/CAS, uncertain attempt recovery and immutable evidence | P3A-01..10; no network authority, full trading gates remain |
| Binance Demo P4 baseline policy | PLANNED; implementation pending | `docs/specs/binance-demo-phase4-baseline-policy.md` | daily net PnL/return, DD/day loss/exposure, policy/intent parity | P0–P3 ready; maximum-history replay and new forward before bounded automatic demo |
| Binance Demo interaction and decision audit | AUD-A/B1/B2/B3/C1/C2a/C2b1 and UID repair implemented; 217 focused GREEN; full audit incomplete | `docs/specs/binance-demo-interaction-decision-audit.md` | independent expected/ACKed/gap n/N, sealed ancestry/receipts/full-tail backup/restore, hold history, capture UNKNOWN, secret/UID redaction | authoritative holds and ledger/full-chain/active-head backup before reclamation; live rebinding/analytics and future OMS/policy audit |
| Binance Demo P5 outcomes and training dataset | PLANNED; implementation pending | `docs/specs/binance-demo-phase5-outcomes-training-dataset.md` | decision/fill/mature-label coverage, reconciled daily result and dataset provenance | capture ledger before first trade; verified exports/revisions before training |
| Binance Demo P6 profit hypothesis evaluation | PLANNED; implementation pending | `docs/specs/binance-demo-phase6-profit-hypothesis-evaluation.md` | absolute daily earning and paired financial uplift, CI/SESOI/power, risk | mature dataset; independent maximum-history and new frozen forward; no direct deployment |
| Binance Demo P7 autonomous promotion | PLANNED; implementation pending | `docs/specs/binance-demo-phase7-autonomous-promotion.md` | actual canary financial gate, exact-scope activation and safe rollback | P3/P6 evidence; disjoint fresh cohorts and bounded release authority before updates |
| Protected one-bar SELL action advantage | 186-day causal action-value study REJECTED; no live change | `docs/specs/exit-action-advantage.md` | concrete hold-vs-sell cash delta, net alpha, early capture, giveback and drawdown | separately registered execution hypothesis; rejected deferral threshold not retuned |
| Joint direction and conditional amplitude | 186-day causal prequential study REJECTED; no live change | `docs/specs/joint-direction-amplitude.md` | calibrated direction probability, conditional magnitude, after-cost alpha and unique early capture | separately registered exit-action hypothesis; rejected architecture not retuned on exposed TEST |
| Impulse-speed CatBoost expected net edge | 186-day retrospective prequential experiment REJECTED; no live change | `docs/specs/impulse-entry-catboost.md` | after-cost account alpha, unique early leader capture, forecast errors and causal evidence timing | new registered target/exit hypothesis and fresh forward; rejected threshold not retuned |
| Entry economics and replacement turnover | 186-day retrospective paired study complete; all three hypotheses REJECTED; no live change | `docs/specs/turnover-economics-replay.md` | additive cash costs, net alpha, unique early leader capture, turnover and drawdown | new registered entry/exit edge hypothesis; rejected filters not retuned on exposed TEST |
| Production capacity CatBoost pre-gate | maximum-archive retrospective study REJECTED; no live change | `docs/specs/production-capacity-catboost.md` | paired switching-cost return, daily leader/capture guardrails, canonical baseline provenance | different registered hypothesis, complete PIT population and new forward evidence; rejected ranker remains disabled |
| CatBoost second-scale book order flow | completed retrospective 5/10/30sec diagnostic; negligible incremental OFI gain; no live change | `docs/specs/second-order-flow-catboost.md` | matched displacement/direction errors, OFI/book ablation, control losses and coverage | maximum pinned raw-state archive; fresh forward and after-cost actual-portfolio proof before adoption |
| Minute price paths: CatBoost / DeepLOB regression | registered direct +1..+5m price-path diagnostic; disclosed historical TEST; no live change | `docs/specs/minute-price-path-regression.md` | same-origin forecast/actual prices, displacement MAE/RMSE vs zero return, exact direction counts and calibration-only interval coverage | maximum pinned archive; fresh independent forward and actual-portfolio proof before adoption |
| Minute direction: CatBoost / DeepLOB | registered public-L2 experiment; synchronized frozen forecast/history/fact views; no live policy change | `docs/specs/minute-direction-catboost-deeplob.md` | common-cohort 1/3/5m direction, class/base rates, calibration, paired daily losses and after-cost portfolio diagnostic | maximum reconstructable archive; actual-candidate PIT/execution replay and new forward shadow before adoption |
| Price versus volatility bot overlays | registered retrospective walk-forward comparison; no live policy change | `docs/specs/price-volatility-bot-comparison.md` | unified after-cost return/BTC alpha, drawdown/exposure, leader capture, paired block CI and forecast losses | maximum recovered population/window; full PIT/execution parity and new forward evidence required |
| BTC/ETH/SOL forecasting interview demo | nine methods including ETS, Prophet, LSTM/TFT; one current 15-minute UTC batch; portable research release | `docs/specs/research-forecast-notebook.md` | single-origin OOF/test paths, 30-day paired errors, calibrated/native quantiles, future-mutation/prefix and native-state equivalence | new weights remain forward candidates; Persistence hidden from demo, internal control/production fallback retained; trading gates unchanged |
| BTC leader entry/exit hypothesis | pre-registered causal hourly research; raw/cache archive formats separated; no live approval | `docs/specs/btc-leader-entry-exit.md` | delayed correlations, false signals, 2x amplification, paired after-cost exits | maximum local history; train-only selection; separate prospective validation |
| Maximum candidate population parity | closed-prefix vs batch generator audit; research-only, not live-policy certification | `docs/specs/candidate-population-parity.md` | all candidate fields/multiplicity, frame denominators, causal prefix coverage | maximum-period result plus independent monitor BUY-path equivalence |
| Certified learning lifecycle | proof-bound issuance, disjoint cohorts, admission/rollback receipts and actual canary exit collection; no production approval | `docs/specs/certified-learning-lifecycle.md` | verified proof scope, cohort-bound durable entries/exits, fallback receipts | full BUY-path parity, complete marked canary/control portfolios and genuine forward evidence |
| Automatic portfolio evidence intake | signed-evidence discovery; checkpoint cooldown accounting and explicit maximum parity differences; no synthetic approvals | `docs/specs/automatic-portfolio-evidence-intake.md` | certified phase readiness, independent rejection, exact batch/stream difference evidence | rerun maximum execution parity; candidate-generation/live BUY parity, raw/PIT certification and genuine forward cohorts |
| Live BUY/replay contract and loss audit | diagnostic conditional probes and maximum frozen-trade loss decomposition; no production change | `docs/specs/live-buy-replay-contract-audit.md` | hourly hold contract, external-agent capacity, trade/cost denominators and receipt/source integrity | full live BUY/SELL historical parity and causal PnL effects remain unproven |
| Prediction-error optimization loop | scheduled bounded historical search; production adoption remains gated | `docs/specs/prediction-error-optimization-loop.md` | validation Brier, paired test error, immutable snapshot identity and independent portfolio gates | live BUY parity and untouched maximum/forward portfolio certification required |
| Replay/live holding-period alignment | replay-only base-limit correction and flushed per-series research progress; production unchanged | `docs/specs/replay-live-holding-contract.md` | every entry branch, custom limits, maximum paired rerun with frozen sources | full live BUY and independent portfolio/forward gates remain required |
| Prospective full-policy portfolios | incremental shared engine and explicit logical authority; release remains evidence-gated | `docs/specs/prospective-full-policy-portfolios.md` | complete closed frames, persistent BUY/SELL state, paired after-cost portfolios | maximum-period parity and sealed/forward/canary evidence before adoption |
| Local logical learning processes | same-user opt-in runtime; explicit stopped-SID migration with backup; no OS isolation or strategy approval | `docs/specs/local-logical-learning-runtime.md` | role liveness, causal observations, pre-holdout training, explicit isolation mode | genuine certified portfolios and full Harness PASS remain required |
| Scheduled independent forward evidence | prospective collector, fixed holdout isolation, lock-safe bootstrap feed and least-privilege batch-logon S4U tasks | `docs/specs/scheduled-forward-evidence.md` | causal arrival coverage, mature labels, isolated role SID, signed portfolio release gate | verify candidate readiness and prospective coverage; no proxy promotion |
| Validated ranker rollout | independent account gate and disabled bounded runtime adapter; no approval | `docs/specs/validated-ranker-rollout.md` | paired after-cost portfolios, block-bootstrap CI, exact model/authority binding | certify actual history/forward population; deploy separate authority ACLs; enable only after gates |
| Closed-grid policy replay | current-rule baseline diagnostic; stale/gapped valuations rejected | `docs/specs/closed-grid-policy-replay.md` | complete BTC cadence, fresh holding marks, maximum archive baseline | complete population and champion/challenger parity still required |
| Independent ten-slot replay foundation | after-cost fixed-T5 diagnostic; no release approval | `docs/specs/independent-ten-slot-replay.md` | cash reconciliation, capacity, paired simulated net return | champion admission/SELL parity, continuous drawdown and benchmark still required |
| Causal entry reconstruction | retrospective diagnostic; conflicting duplicates quarantined | `docs/specs/causal-entry-reconstruction.md` | unique IDs, price coverage, next-minute-open paired return proxy | exact fills, portfolio replay and sealed forward evidence still required |
| Historical evaluation and release controller | retrospective audit; fail-closed readiness only | `docs/specs/historical-evaluation-release-controller.md` | maximum available post-exposure proxy deltas, immutable evidence, release blockers | sealed portfolio replay and canary adapter required; no production adoption yet |
| Independent forward evaluator | prospective foundation; no production promotion | `docs/specs/independent-forward-evaluator.md` | frozen future paired Top-1 proxy delta, daily CI, provenance coverage | accumulate sealed future evidence; historical portfolio replay and promotion remain separate |
| Candidate label recovery loop | data repair; no trading-policy change | `docs/specs/candidate-label-recovery-loop.md` | mature pending rows/targets, invalid data rejection, recovery status | repair maximum-history backlog; independently re-evaluate training readiness |
| Continuous signal improvement | required architecture; implementation pending | `docs/specs/continuous-signal-improvement.md` | independent learning evaluation, early/realized capture, after-cost portfolio outcome, promotions and rollbacks | repair labels, independent evaluation, maximum-period replay, shadow/canary and automatic gated adoption |
| External Binance Top-50 screen validation | maximum-period research complete; `static_target` baseline validated, `screen_v1` rejected; production unchanged | `docs/specs/external-top50-screen-validation.md` | Top-1 hit rate, Top-10 precision, entrant recall, base-rate lift, paired daily precision delta | implement only a separately specified forward shadow for `static_target`; do not promote `screen_v1` |
| Static-target Top-50 forward shadow | shadow-only implementation | `docs/specs/static-target-top50-forward-shadow.md` | forward Top-1, Top-10 precision, entrant recall, base-rate lift, paired precision delta, scheduled-slot coverage | collect at least 30 eligible forward days; passing gate requires separate production review and cannot auto-promote |
| Static-target 3h rank-velocity validation | maximum-period research complete; candidate rejected; production unchanged | `docs/specs/static-target-rank-velocity-validation.md` | Top-1 hit rate, Top-10 precision, entrant recall, base-rate lift, paired daily precision delta, holdout stability, MDE | retire the fixed rank-velocity blend; keep `static_target` unchanged |
| Spec-first workflow | shipped | `docs/specs/spec-first-workflow.md` | regression safety, reproducibility | use for every non-trivial change |
| Truth Harness | shipped enforcement; compliance may fail closed | `docs/specs/truth-harness.md` | evidence provenance, denominator integrity, MD/config parity | run `full` before analysis and `change --staged` before handoff |
| Continuous improvement control plane | architecture v2.2; Phase -1 `FixtureDeltaValidatorAdapter` complete; Phase 0 measurement foundation complete; Phase 1 durable loop completed one decision-grade real terminal result; production unchanged | `docs/specs/continuous-improvement-control-plane.md`, `docs/specs/control-plane-walking-skeleton.md`, `docs/specs/phase0-evidence-capacity.md`, `docs/specs/phase1-durable-experiment-loop.md` | immutable evidence, power precheck, attempt throughput, terminal reasons, independent verifier agreement, evidence cost | run Phase 2 frozen-world AgentNecessityGate before admitting LLM-selected experiments |
| Immutable policy epoch and label provenance | shipped measurement safety; live cohort collection restored and legacy-rescan laundering blocked | `docs/specs/policy-epoch-label-provenance.md` | verified-row coverage, epoch separation, temporal holdout integrity | observe new causal rows and mature labels before ranker retraining/promotion |
| Candidate dataset quality and online learning | shipped collection recovery and guardrails; semantic policy epoch bridged with evidence; online ranker remains shadow-only after terminal rejection | `docs/specs/candidate-dataset-quality-online-learning.md` | exact label recovery, candidate-wide maturity, action diversity, query-group validity, purged split viability, zero lost-write canary | continue guarded causal collection; do not promote while held-out Top-N evidence is mixed and canonical 30d portfolio alpha is negative |
| Objective leader admission replay | old objective evidence superseded; all profiles remain disabled | `docs/specs/objective-leader-admission-replay.md` | early capture, lead time, precision, canonical alpha, drawdown | rerun only against daily day-symbol labels before reusing a conclusion |
| Daily watchlist objective replay | shipped; corrected 30d control established on 435 day-symbol labels | `docs/specs/daily-watchlist-objective-replay.md` | daily leader-pair capture, early capture, precision, coverage | use only this denominator for subsequent ranking replay |
| Objective candidate ranking replay | maximum-period complete; structural no-effect, extension profile rejected | `docs/specs/objective-candidate-ranking-replay.md` | daily early capture, pair recall, precision, regret, canonical alpha | build causal capacity-conflict dataset; keep production ordering unchanged |
| Full watchlist rotating monitor | shipped under guarded forward canary | `docs/specs/full-watchlist-rotating-monitor.md` | objective-population coverage, sweep latency, early capture | review seven complete forward days before claiming recall uplift |
| Scout objective and metric contract | shipped | `SCOUT_OPTIMIZATION_SPEC.md` | `watchlist_top_bought`, `early_captures`, `false_positive_buys` | keep current |
| Signal-quality evaluator | shipped | `skills/signal-quality-evaluator/SKILL.md` | `miss_rate`, `capture_ratio_at_entry`, `exit_efficiency`, `giveback_pct` | feed hypothesis queue |
| Exit-quality auditor | shipped measurement-only | `docs/specs/exit-quality-auditor.md` | `exit_efficiency`, `giveback_pct`, `top_mover_exit_failure_count`, `negative_after_mfe_count` | choose SELL hypotheses for replay; no live SELL change |
| Post-exit failure learner | online shadow learning; first learned tail-action family terminally rejected on maximum-period OOS replay; production unchanged | `docs/specs/exit-failure-discriminator.md`, `docs/specs/learned-exit-tail-policy-replay.md` | chronological OOS wrong-exit precision, action delta, worse-rate, p10, win rate | keep continuation learner diagnostic; train a causal action-advantage model before any further tail or cooldown replay |
| Observable exit-tail selector | shadow profile failed live-forward gate | `docs/specs/observable-tail-selector-replay.md` | selected-case delta, selected-case worse-rate, false-positive allow-rate, forward tail labels | reject `non_ema_mfe150`; search a materially different selector; no live SELL change |
| Shadow suspicious re-entry | measurement repaired; threshold relaxation rejected | `docs/specs/shadow-suspicious-reentry-scorecard.md` | registered watches, T+2/T+5/T+10 returns, final alerts | keep thresholds; collect new independent cohort |
| Research-universe shadow labels | repaired and maximum-period backfilled | `docs/specs/research-universe-shadow-collector.md` | mature label coverage, malformed-row quarantine, label freshness | held-out profile replay; no BUY expansion from broad rules |
| Daily critic scheduler recovery | shipped measurement fix | `docs/specs/daily-critic-scheduler-recovery.md` | final critic availability, due-slot recovery, scheduler isolation | observe seven consecutive on-time final artifacts |
| Daily learning progress report | shipped reporting with explicit fail-closed OOS training-quality block, Telegram-safe chunking, target-day readiness, and same-day recovery delivery; model freshness remains separate from progress | `docs/specs/daily-learning-progress-report.md`, `docs/specs/learning-progress-coverage-calibration.md` | paired early-capture numerator/denominator, Wilson difference interval, top-mover capture/exit cohort, complete OOS Top-1/3/5 ranker-vs-baseline evidence, target-day Telegram delivery | retry after downtime or delayed finals; publish objective direction only after immutable-goal provenance, paired-evidence, and uncertainty gates pass |
| Watchlist-filtered top-mover denominator | shipped measurement correction | `docs/specs/watchlist-filtered-top-mover-denominator.md` | `watchlist_top_capture_rate_pct`, `watchlist_top_early_capture_rate_pct`, `exchange_top_in_watchlist` | use filtered denominator for operator reports |
| Main top-gainer intraday feature parity | shipped bugfix | `docs/specs/main-top-gainer-intraday-feature-parity.md` | `top_gainer_score`, `today_change_pct`, `forecast_return_pct`, false-positive pressure | monitor next daily report; thresholds unchanged |
| Early trend detection parity audit | shipped bugfix | `docs/specs/early-trend-detection-parity-audit.md` | `today_confirmed`, `accuracy_gate`, early-mode admission parity | monitor next daily report; thresholds unchanged |
| Dynamic Telegram menu build badge | shipped operational fix | `docs/specs/dynamic-menu-build-badge.md` | operator version confidence, release verification | menu should show current git commit/date |
| Telegram menu control-plane resilience | shipped and production-canary verified 2026-08-25 | `docs/specs/telegram-menu-control-plane-resilience.md` | menu response latency, `getUpdates` continuity, evidence-write ordering, startup evidence scan count | monitor control delivery and evidence rewrite errors |
| Cross-layer post-exit re-entry guard | shipped safety bugfix | `docs/specs/cross-layer-post-exit-reentry-guard.md` | operator signal consistency, churn prevention | market agent respects recent main exits |
| Watchlist top lifecycle audit | research-only diagnostic | `docs/specs/watchlist-top-lifecycle-audit.md` | `early_failures`, `v2_to_buy_delay_min`, `exit_failures`, `exit_efficiency`, `giveback_pct` | use to choose replay-backed early/exit hypotheses |
| Early RSI-WEAK exit causal replay | research-only, replay gate required | `docs/specs/early-rsi-weak-exit-causal-replay.md` | net PnL delta, worse-rate, p10 delta, exit efficiency, giveback | advance only a validation+holdout winner to max-period portfolio replay |
| Impulse expansion protected profit tail | research-only, replay gate required | `docs/specs/impulse-expansion-profit-tail-replay.md` | retained PnL, net tail delta, worse-rate, p10 downside, re-entry churn | advance only a robust temporal winner to portfolio replay |
| Ranker training freshness | shipped operational fix | `docs/specs/ranker-training-freshness.md` | model freshness, learning-loop reliability | retrain on newer local dataset even after restored row-count rollback |
| Blocked-winner focus audit | shipped diagnostic tooling | `docs/specs/blocked-winner-focus-audit.md` | blocked-winner explainability, operator answer latency | use for specific “why was/wasn't symbol bought?” checks |
| Watchlist rescue admission replay | research-only implementation | `docs/specs/watchlist-rescue-admission-replay.md` | early watchlist capture, ret5 precision, missed-winner rescue candidates | advance only if holdout profile passes gate |
| 1m wake-up scout | shipped shadow-assisted | `SCOUT_OPTIMIZATION_SPEC.md` | `wakeups`, `admitted`, `buy_conversion`, `top_mover_conversion` | live funnel review |
| Early trend-start mode | replay-only research, first profile rejected | `docs/specs/trend-start-mode.md` | `capture_rate`, `capture_ratio_at_entry`, `lead_time_to_final_top_min`, `trade_precision`, `PnL` | next narrower replay profile |
| Multi-day regime-start watch | shadow profile rejected offline and live-forward | `docs/specs/regime-start-watch.md` | holdout useful precision, 5d return/MFE/MAE, alerts per active day, POL detection time | retire `base_recovery_v1`; Telegram remains disabled |
| Slow persistent 1h trend validation | maximum-period research rejected; production and shadow unchanged | `docs/specs/slow-persistent-trend-max-period.md`, `docs/reports/slow-persistent-trend-max-period-2026-09-03.md` | useful precision/base-rate lift, net 24h return, p10, TRX detection time | retire registered profiles; require materially new pre-registered hypothesis and fresh holdout |
| BTC early trend WATCH | retired after post-deploy forward gate failure | `docs/specs/btc-early-trend-watch.md` | 6h/12h return stability, positive rate, alert deduplication | dedicated WATCH off; retain broad V2 shadow |
| Agent entry quality gates | shipped | `docs/specs/agent-entry-quality.md` | `trade_precision`, `false_positive_buys`, `blocked_winners` | replay before any relaxation |
| Local control-plane reliability | shipped | `docs/specs/local-control-plane-reliability.md` | process health, duplicate-launch avoidance | keep operational-only |
| Telegram positions freshness | shipped operational fix | `docs/specs/telegram-positions-freshness.md` | operator display correctness, stale-position avoidance | keep cache fallback-only |
| Local context MCP | local tooling | `docs/specs/local-context-mcp.md` | context-read latency, report compactness | keep outside trading path |
| Full-stack restart helper | shipped local tooling | `docs/specs/full-stack-restart-helper.md` | restart success, operator recovery time | keep operational-only |
| Repository skills tooling | shipped local tooling | `docs/specs/repo-skills-tooling.md` | workflow reuse, review consistency | keep outside trading path |
| Market-data / execution scaffold | research-only | `docs/specs/market-data-execution-research-scaffold.md` | replay/live parity groundwork, slippage realism | no production import without later gate |
| Local artifact hygiene | shipped local tooling | `docs/specs/local-artifact-hygiene.md` | status readability, secret hygiene | keep operational-only |
| P0 measurement hardening | shipped measurement-only | `docs/specs/p0-measurement-hardening.md` | report coverage, funnel loss point, exit lifecycle | use before next algorithm change |
| Agent mode rescue replay | research-only | `docs/specs/agent-mode-rescue-replay.md` | `capture_rate`, `trade_precision`, `pnl_total`, entry timing | compare `agent_allowed` vs `agent_mode_rescue` before any live change |
| Wake-up confirmed agent rescue | research-only | `docs/specs/wakeup-confirmed-agent-rescue.md` | `capture_rate`, `trade_precision`, `pnl_total`, temporal rescue admissions | evaluate only on windows with wake-up coverage |
| Belief-state v2 architecture | research-only, dual-belief design | `docs/specs/belief-state-v2-architecture.md` | state reconstruction quality, environment-belief quality, later policy uplift | build environment separability before RL |
| V2 sequence dataset builder | research-only | `docs/specs/v2-sequence-dataset-builder.md` | sequence coverage, transition count, gap diagnostics | label lifecycle states before model fitting |
| V2 sequence coverage audit | research-only | `docs/specs/v2-sequence-coverage-audit.md` | transition density, contiguous coverage, longest usable history | choose data-repair strategy before state modeling |
| V2 canonical market history | research-only | `docs/specs/v2-canonical-market-history.md` | contiguous OHLCV coverage, missing-interval count | choose canonical history source before lifecycle labels |
| V2 canonical history store | research-only | `docs/specs/v2-canonical-history-store.md` | stored slice count, continuity, provenance | define population/backfill policy |
| V2 history coverage plan | research-only planning | `docs/specs/v2-history-coverage-plan.md` | continuous days, valid-symbol ratio, missing-bar count | implement historical population adapter |
| V2 history population adapter | research-only | `docs/specs/v2-history-population-adapter.md` | valid-symbol ratio, contiguous slices, missing intervals | populate canonical store before lifecycle labels |
| V2 hindsight lifecycle labeling | research-only implementation | `docs/specs/v2-hindsight-lifecycle-labeling.md` | label balance, transition quality, leakage control | sensitivity audit before reconstruction |
| V2 lifecycle label sensitivity audit | research-only | `docs/specs/v2-lifecycle-label-sensitivity-audit.md` | teacher-label stability, threshold robustness | complete before reconstruction |
| V2 soft teacher confidence | research-only | `docs/specs/v2-soft-teacher-confidence.md` | teacher uncertainty, confidence-weighted training readiness | use before reconstruction baseline |
| V2 state reconstruction baseline | research-only | `docs/specs/v2-state-reconstruction-baseline.md` | weighted accuracy, macro F1, per-state recall | beat naive baseline before filtering |
| V2 belief filter v1 | research-only | `docs/specs/v2-belief-filter-v1.md` | filtered macro F1, emerging recall, belief normalization | beat isolated baseline before policy work |
| V2 belief calibration audit | research-only complete | `docs/specs/v2-belief-calibration-audit.md` | early recall vs late-state trade-off | balanced filter selected before policy |
| V2 offline decision environment | research-only implementation | `docs/specs/v2-offline-decision-environment.md` | deterministic rewards, legal actions, policy-comparison readiness | add fixed policy baselines before offline RL |
| V2 offline policy baselines | research-only implementation | `docs/specs/v2-offline-policy-baselines.md` | oracle gap, reward decomposition, policy anchors | inspect baseline gap before learned policies |
| V2 belief action calibration | research-only implementation | `docs/specs/v2-belief-action-calibration.md` | thresholded action quality, trade explosion control | tune belief-to-action bridge before RL |
| V2 policy gap audit | research-only implementation | `docs/specs/v2-policy-gap-audit.md` | admission-vs-exit loss attribution | choose next policy architecture before RL |
| V2 entry admission dataset | research-only implementation | `docs/specs/v2-entry-admission-dataset.md` | v1-feature reuse coverage, admission readiness | compare belief-only vs v1-enriched admission baselines |
| V2 v1 structural projection | research-only implementation | `docs/specs/v2-v1-structural-feature-projection.md` | dense projected-v1 coverage, lifecycle separation | compare projected-v1 admission baselines |
| V2 entry admission baselines | research-only implementation | `docs/specs/v2-entry-admission-baselines.md` | noise rejection, emerging recall, admission precision | compare baseline families before reward replay |
| V2 entry admission reward replay | research-only implementation | `docs/specs/v2-entry-admission-reward-replay.md` | total reward, false-buy penalty, trade-count reduction | validate admission in offline environment |
| V2 residual gap decomposition | research-only implementation | `docs/specs/v2-residual-gap-decomposition.md` | residual admission vs exit loss attribution | choose next dominant architecture slice |
| V2 exit quality baselines | research-only implementation | `docs/specs/v2-exit-quality-baselines.md` | giveback, realized PnL, exit reward | choose first better transparent exit profile |
| V2 exhaustion discrimination audit | research-only implementation | `docs/specs/v2-exhaustion-discrimination-audit.md` | mature-vs-exhaustion separability | choose rule baseline vs richer temporal features |
| V2 exhaustion-aware exit baselines | research-only complete, first-pass manual rules rejected | `docs/specs/v2-exhaustion-aware-exit-baselines.md` | replay-tested exit reward, giveback, false early exit | move to temporal / supervised exit modeling |
| V2 temporal exit baselines | research-only first pass complete | `docs/specs/v2-temporal-exit-baselines.md` | replay-tested temporal exit reward, giveback, false early exit | robustness test `mature_decay_late_rise` before promotion |
| V2 temporal exit robustness | research-only complete, locally robust | `docs/specs/v2-temporal-exit-robustness.md` | local-grid reward stability | test window / regime stability before promotion |
| V2 temporal exit window stability | research-only complete, promising but regime-sensitive | `docs/specs/v2-temporal-exit-window-stability.md` | per-window reward stability | explain the losing latest window before promotion |
| V2 temporal exit failure-slice audit | research-only complete, coherent weak-structure slice found | `docs/specs/v2-temporal-exit-failure-slice-audit.md` | winning-vs-losing slice explainability | test conditional temporal-exit hypotheses next |
| V2 market-environment taxonomy | research-only implementation | `docs/specs/v2-market-environment-taxonomy.md` | policy-relevant environment vocabulary | test separability before classifier |
| V2 market-environment separability audit | research-only first pass complete | `docs/specs/v2-market-environment-separability-audit.md` | favorable-vs-unfavorable day separability | build first classifier-switched replay baseline |
| V2 market-environment switch replay | research-only first pass complete | `docs/specs/v2-market-environment-switch-replay.md` | oracle vs causal switched-policy reward | improve causal environment belief; first classifier rejected |
| V2 market-environment belief v1 | research-only first pass rejected | `docs/specs/v2-market-environment-belief-v1.md` | rolling belief quality, switched-policy reward, abstention | diagnose lag / feature / target failure before next belief model |
| V2 market-environment target design | research-only complete | `docs/specs/v2-market-environment-target-design.md` | target disagreement, horizon balance, structural future mix | use 1h/2h future-horizon policy advantage for next belief model |
| V2 market-environment horizon-belief diagnostic | research-only complete, current classifier rejected | `docs/specs/v2-market-environment-horizon-belief-diagnostic.md` | causal horizon-target accuracy, wrong-confidence, coverage | improve market observation features before switched replay |
| V2 market observation feature audit | research-only complete, near-majority only | `docs/specs/v2-market-observation-feature-audit.md` | richer observation separability, horizon-target accuracy | add stronger observations before switched replay |
| V2 market-environment edge target audit | research-only complete, rejected | `docs/specs/v2-market-environment-edge-target-audit.md` | actionable edge separability, no-edge coverage | build stronger market-breadth observations before switched replay |
| V2 market breadth observation store | research-only complete, useful but below promotion gate | `docs/specs/v2-market-breadth-observation-store.md` | causal breadth separability, horizon-target accuracy | feature selection / regularization before switched replay |
| V2 v1 market-structure feature audit | research-only complete, selected features passed diagnostic gate | `docs/specs/v2-v1-market-structure-feature-audit.md` | v1 feature reuse, causal horizon-target accuracy | run selected-feature switched replay |
| V2 selected-feature market switch replay | research-only complete, rejected | `docs/specs/v2-selected-feature-market-switch-replay.md` | switched reward vs fixed policies, wrong-confident loss | build reward-weighted selector before switched replay |
| V2 reward-weighted market selector | research-only partial pass: 2h advances, 1h rejected | `docs/specs/v2-reward-weighted-market-selector.md` | reward-weighted switch reward, downside loss | full offline replay required before telemetry |
| V2 reward-weighted market selector offline replay | research-only complete, rejected | `docs/specs/v2-reward-weighted-market-selector-offline-replay.md` | full environment reward, trade-count safety | decompose selector failure before redesign |
| V2 selector failure decomposition | research-only complete | `docs/specs/v2-selector-failure-decomposition.md` | loss source attribution, stale-choice impact, action mismatch | split entry selector from position-aware exit selector |
| V2 position-aware exit selector | research-only complete, first manual profiles rejected | `docs/specs/v2-position-aware-exit-selector.md` | position-aware exit reward, giveback, trade-count safety | build action-level exit advantage labels |
| Research early-trend discriminator | research replay; production unchanged | `docs/specs/research-early-trend-discriminator-replay.md` | chronological persistent-upside precision/recall, strict-label stability, final-critic top-mover direction | advance only to independent shadow after untouched holdout and north-star gate |
| V2 action-level exit advantage dataset | research-only complete | `docs/specs/v2-action-level-exit-advantage-dataset.md` | sell-vs-hold advantage labels, feature coverage | train chronological baseline exit-advantage model |
| V2 exit advantage baseline model | research-only complete, first linear model rejected | `docs/specs/v2-exit-advantage-baseline-model.md` | holdout directional accuracy, captured advantage vs naive baselines | compare nonlinear / binned model families |
| V2 exit advantage model-family comparison | research-only complete, binned models rejected | `docs/specs/v2-exit-advantage-model-family-comparison.md` | captured advantage vs always-sell proxy, sell rate, bad sells | add explicit trade-path context features |
| V2 shadow signal observer | expedited shadow-only | `docs/specs/v2-shadow-signal-observer.md` | transition timeliness, alert precision, later outcome alignment | observe tomorrow; never trade |
| V2 shadow explainability | expedited shadow-only | `docs/specs/v2-shadow-explainability.md` | answer latency, why/why-not coverage | required before operator observation |
| V2 shadow alert policy | expedited shadow-only | `docs/specs/v2-shadow-alert-policy.md` | alert precision, operator noise | Telegram only for upside discovery |
| V2 shadow operator notification policy | expedited shadow-only | `docs/specs/v2-shadow-operator-notification-policy.md` | operator noise, summary usefulness | no realtime Telegram until learned policy |
| V2 shadow daily summary | expedited shadow-only | `docs/specs/v2-shadow-daily-summary.md` | daily discovery count, confirmation ratio, operator noise | daily post-factum report |
| V2 daily scorecard | shipped measurement-only | `docs/specs/v2-daily-scorecard.md` | `v2_top_recall_pct`, `v2_top_precision_pct`, `v2_confirmation_ratio`, `v2_handoff_bought_pct` | review day-over-day / week-over-week before any V2 promotion |
| V2 upside precision discriminator | research-only diagnostic | `docs/specs/v2-upside-precision-discriminator.md` | `baseline_precision_pct`, `slice_precision_pct`, `slice_recall_pct`, `false_favorable_reduction_pct` | advance only a replay candidate, never production directly |
| V2 early admission full-candidate backtest | research-only diagnostic | `docs/specs/v2-early-admission-full-backtest.md` | top precision/recall, false-favorable rate, hold-to-close return, MFE | advance only to portfolio-aware replay if gate passes |
| V2 wake-up to V1 bridge replay | research-only diagnostic | `docs/specs/v2-wakeup-v1-bridge-replay.md` | top precision/recall, ret5 precision, candidate pressure, V2→V1 delay | advance only to portfolio-aware replay if gate passes |
| V2 unified runtime integration | planned | `docs/specs/v2-unified-runtime-integration.md` | one-command startup, runtime health, release parity | required before any live-shadow worker |
| Signal-quality feedback policy | shipped narrow auto-apply | `docs/specs/cooldown-relaxation-replay.md` | `cooldown_harm`, PnL, precision, Top-20 capture | base cooldown `2`; require max-period + stability evidence |
| Peak-risk lifecycle telemetry | shadow-only; accumulated cohort has no edge | `docs/specs/peak-risk-shadow.md` | event count, exit-minus-alert delta, false-positive continuation rate | no exit change; require a materially different profile |
| Hypothesis queue | shipped diagnostic-only | `docs/specs/hypothesis-queue.md` | ranked hypotheses, linked evidence, replay status | no auto-apply |
| Agent non-losing replacement guard | shipped replay-validated; post-deploy warning | `docs/specs/portfolio-replacement-behavior-replay.md` | replacement uplift, Top-20 capture, precision, harmed replacements | optimize frozen replay, rerun 30d/14d; keep current guard pending result |
| Unified portfolio replacement | planned | `SCOUT_OPTIMIZATION_SPEC.md` | opportunity cost, replacement uplift, capture under `10/10` | replay grid required |
| Canonical unified portfolio alpha | measurement-only shipped; local maximum-available replay restored | `docs/specs/canonical-portfolio-alpha.md` | net portfolio return after costs, BTC benchmark return, `net_alpha_after_costs`, drawdown | current 30d baseline is decision-grade but deeply negative; use paired frozen-cache comparisons before any trading promotion |
| GitHub-inspired portfolio controls | research-only replay harness | `docs/specs/github-inspired-portfolio-controls.md` | `pnl_total`, `trade_precision`, `capture_rate`, `exit_efficiency`, `giveback_pct` | 30d regime split before any live adoption |
| BTC benchmark admission | research-only complete; not promoted | `docs/specs/btc-benchmark-admission-replay.md` | net PnL, BTC PnL, bypass admissions, holdout stability | collect four more frozen-profile rotation cases; no live change |
| Closed-bar discovery routing | shipped correctness repair | `docs/specs/closed-bar-discovery-cadence.md` | closed-bar routing delay, candidate suppression | monitor live discovery duration and post-close latency |
| Multi-day swing entry and peak exit | offline research | `docs/specs/swing-cycle-replay.md` | full cycle recall and precision, exit lag, shared equity | independent forward validation before any deployment |
| Trend starts versus short rebounds | offline research | `docs/specs/swing-start-features.md` | early precision, rebound rate, forward continuation, full cycles | independent forward confirmation |
| Five multi-day entry hypotheses | offline research | `docs/specs/swing-five.md` | early entries, same-ticket exits, shared account | separate matched controls and forward validation |
| Five independent trend strategies | offline research | `docs/specs/swing-regimes.md` | first-third fills, retained peaks and pooled equity | forward validation before adoption |
| Ranking, exhaustion exit and replacement | offline research | `docs/specs/swing-factorial.md` | eight shared accounts, early entries, retained peaks, costs | forward validation before adoption |
| Five ways to manage multi-day positions | offline research | `docs/specs/swing-hold.md` | 32 combinations, partial exits, weighted peak capture | forward validation before adoption |
| Multi-day regimes, forecasts and peak exits | offline research | `docs/specs/swing-objective.md` | full-cycle utility, 32 portfolios, risk and peak timing | forward validation before adoption |
| Extending the RFO reference account | offline research | `docs/specs/swing-extension.md` | smooth rises, adaptive gates, groups, hold value, sizing | forward validation before adoption |
| Multi-day coverage with a loss budget | offline research | `docs/specs/swing-capture.md` | continuation, accumulation, duration, staged entries, coverage | independent forward validation |
| Core plus quiet recovery specialist | offline research | `docs/specs/swing-dual.md` | independent alerts, shared equity, capital reserves | independent forward validation |
| Entry coverage and peak retention | offline research | `docs/specs/swing-coverage.md` | mixed entries, protective exits, external pairs | independent forward validation |
| Five swing selection tests | offline research | `docs/specs/swing-selection.md` | demand, relative strength, structure, duration, exhaustion | independent forward validation |
| Swing path forecasts and AW + S transfer | offline research | `docs/specs/swing-path.md` | advance conditions, recovery, excursions, active exits, AW + S | independent forward validation |
| AW + S winners and missed legs | offline research | `docs/specs/swing-refinement.md` | attribution, quiet alerts and correction exits | independent forward validation |
| Swing transitions and remaining potential | offline research | `docs/specs/swing-transition.md` | early entries, forward returns and peak timing | no deployment |
| Unified swing life cycle | offline research | `docs/specs/swing-lifecycle.md` | 659 pairs, WATCH, BUY and peak exits | no deployment |
| Swing ranking and capacity | offline research | `docs/specs/swing-capacity.md` | independent alerts, rotation and exhaustion | no deployment |
| Confirmed swing exit progression | offline research | `docs/specs/swing-progression.md` | paired exit improvements on frozen buys | no deployment |
| Opportunity cost of confirmed swing exits | offline research | `docs/specs/swing-opportunity.md` | retained exits and account capacity | no deployment |
| P6 development with adaptive portfolio size | offline research | `docs/specs/swing-adaptive.md` | signal timing, capacity and cash | no deployment |
| P6 allocation and independent alerts | offline research | `docs/specs/swing-allocation.md` | rank, cash, partial sales and corrections | no deployment |
| Independent GPT trends and Binance capital | informational | `docs/specs/independent-p6-trends.md` | uncapped P6 coverage, separate Binance risk | P6_TRACKING_ENABLED |
| P6 near-peak exits | offline research | `docs/specs/p6-crest.md` | uncapped paired exits | no deployment |
| P6 entry quality and missed trends | offline research | `docs/specs/p6-entry.md` | uncapped entry quality, coverage and exits | no deployment |
| P6 and B continuation | offline research | `docs/specs/p6-continuation.md` | five entry blocks and forward persistence | no deployment |
| P6 and B entry value | offline research | `docs/specs/p6-value.md` | expected return, downside, large moves and source models | no deployment |
| P6 and B confirmation timing | offline research | `docs/specs/p6-timing.md` | delayed buys, competing barriers and reassessment | no deployment |
| Staged P6 and B entries | offline research | `docs/specs/p6-stages.md` | watch upgrades, prediction and timing | no deployment |
| P6 and B entry tiers | offline research | `docs/specs/p6-tiers.md` | source-specific entry and priority signals | no deployment |
| P6 and B external data | offline research | `docs/specs/p6-external.md` | spot, derivatives and wallet flow | no deployment |
| P6 and B flow confirmation | offline research | `docs/specs/p6-flow.md` | spot demand, perpetual lead and dynamic D | no deployment |
| AW+S selection and P6 transfer | offline research | `docs/specs/p6-transfer.md` | allocation attribution and unconstrained entry quality | no deployment |
| Frozen P6 market inputs | offline research | `docs/specs/p6-market.md` | depth, exchange flows and placebo controls | no deployment |
| P6 attribution | research and shadow | `docs/specs/p6-attribution.md` | relative results and journal | no orders |
| P6 adaptive exits | offline research | `docs/specs/p6-adaptive-exits.md` | fixed P6 and D QVK comparison | no deployment |
| P6 paired exits | offline research | `docs/specs/p6-exit-pair.md` | common signals and two benchmarks | no deployment |
| P6 capacity alerts | notification and replay | `docs/specs/p6-capacity-alerts.md` | independent observation and deduplicated minute study | no orders |
| Telegram bot Windows logon | local launcher | `docs/specs/bot-logon.md` | one instance after sign-in | remove user shortcut to disable |
| P6 hourly bridge | offline diagnostic | `docs/specs/p6-hour-bridge.md` | unique early legs and peak exits | no deployment |
| P6 alert cascade | offline diagnostic | `docs/specs/p6-alert-cascade.md` | false alerts and retained cycles | no deployment |
| P6 five filters | offline research | `docs/specs/p6-five-filters.md` | retained cycles and false alerts | no deployment |
| P6 B development | offline research | `docs/specs/p6-b-development.md` | false alerts, retained cycles, net mean | no deployment |
| P6 B null | offline controls | `docs/specs/p6-b-null.md` | shuffled cycles and day gate | no deployment |
| P6 market five | offline diagnostics | `docs/specs/p6-market-five.md` | 0-2 daily and shuffled controls | no deployment |
| P6+A pre-2024 | offline audit | `docs/specs/p6-pre24.md` | same-hour selection, exits and portfolio | no deployment |
| P6+A flexible frequency | offline study | `docs/specs/p6-flexible.md` | extra cycles and net outcomes | no deployment |
| P6+A sync | offline study | `docs/specs/p6-sync.md` | paired groups and synchronized signs | no deployment |
| P6+A quality | offline study | `docs/specs/p6-quality.md` | within-group selection and maxT | no deployment |
| P6+A C attribution | offline study | `docs/specs/p6-c-review.md` | paired exits and spot taker flow | no deployment |
| P6+A hold5 | offline study | `docs/specs/p6-hold5.md` | paired extensions and re-entry | no deployment |
| P6+A exitprobe | offline study | `docs/specs/p6-exitprobe.md` | annual hold forecasts and matched controls | no deployment |
| P6+A path14 | offline study | `docs/specs/p6-path14.md` | path ceilings and matched durations | no deployment |
| P6+A crash bridge | offline study | `docs/specs/p6-crashbridge.md` | crash basket and trend overlap | no deployment |
| P6+A regime router | offline study | `docs/specs/p6-regimeroute.md` | pooled vs conditional selection | no deployment |
| P6+A five regimes | offline study | `docs/specs/p6-regime5.md` | conditional selectors and abstention | no deployment |
| P6+A F routing | offline study | `docs/specs/p6-froute.md` | transitions, abstention and CRASH | no deployment |
| Frozen F audit | offline study | `docs/specs/p6-faudit.md` | contemporaneous market and shifts | no deployment |
| F and C coin audit | offline study | `docs/specs/p6-fcoin.md` | ranking, amplitude, flow and shadow replay | no deployment |
| C futures demand | offline study | `docs/specs/p6-cflow.md` | recovery and demand | no deployment |
| C demand isolation | offline study | `docs/specs/p6-cdemand.md` | matched futures comparisons | no deployment |
| C+M causal diagnostics | offline study | `docs/specs/p6-cmlead.md` | lead, absorption, heat and delay | no deployment |
| Broad signal audit | offline study | `docs/specs/p6-broad27.md` | all-coin regression and V2 | no deployment |
| Production alert focus | Telegram | `docs/specs/alert-focus.md` | observation deduplication and destination pin | presentation only |
| Portfolio restart safety | Telegram | `docs/specs/alert-focus.md` | persist before exit alerts and share live counts | restart canary |
| Spot daily digest | Telegram | `docs/specs/spot-digest.md` | all spot bases and live P6 measurement | forward only |
| P6 primary menu | Telegram | `docs/specs/alert-focus.md` | separate confirmed, pending, short and shadow | read only |
| P6 signal cards | Telegram | `docs/specs/alert-focus.md` | live entry and exit vs tracking | presentation |
| P6 Spot 542 | Research | `docs/specs/p6-spot542.md` | uncapped production replay and matched controls | offline |
| Early signal and re-entry labeling | shipped notification correctness repair | `docs/specs/early-signal-reentry-labeling.md` | early blocked-alert clarity, same-day re-entry ordinal | notification-only; score floor 34 retained after rejected max-period rescue |
| Early-signal one-bar persistence replay | maximum-period replay inconclusive; production unchanged | `docs/specs/early-signal-one-bar-persistence-replay.md` | later-BUY conversion, final-top precision, T+10 net, candidate pressure | repair contiguous causal-pair telemetry before rerun; do not promote from 48 aligned cases |
| High-volume breakout score rescue | maximum-period replay rejected; production unchanged | `docs/specs/closed-bar-discovery-cadence.md` | top precision, T+10 net return, positive rate | retire profile; keep score floor 34 |
| Why-no-signal traces | shipped runtime-journal fallback | `docs/specs/p0-observability-foundation.md` | blocker chain per missed top mover, raw/unique counts | connect normalized trace to daily reports |
| P0 observability foundation | shipped runtime-source repair | `docs/specs/p0-observability-foundation.md` | `blocked_reason_harm`, evaluator coverage | monitor critic/runtime source divergence |
| Canonical metrics map | shipped | `docs/specs/metrics-canonical.md` | objective decision consistency | use in roadmap reviews |
| Failure casebook | diagnostic-only complete | `docs/specs/failure-casebook.md` | ranked real failure cases, opportunity cost, replayable hypotheses | replay early-block-to-entry rescue first |
| Trend lifecycle attribution | measurement-only; latest day complete, historical detail partial | `docs/specs/trend-lifecycle-attribution.md` | causal missed stage, remaining opportunity, metric-family separation | use bounded nightly casebook; backfill old capped detail before aggregate claims |
| Early-block-to-entry rescue replay | diagnostic proxy complete, advances to candle replay | `docs/specs/early-block-to-entry-rescue-replay.md` | rescued missed winners, proxy opportunity gain, non-positive cases | implement candle-level causal replay with false-positive gate |
| Early-block rescue event replay | diagnostic-only complete, rejected | `docs/specs/early-block-rescue-event-replay.md` | top15 precision, false-positive ratio, missed-winner coverage | keep diagnostic; needs extra causal discriminator |
| Post-block causal discriminator dataset | research-only complete | `docs/specs/post-block-causal-discriminator-dataset.md` | post-block feature coverage, useful-missed-winner class balance | run chronological discriminator audit |
| Post-block causal discriminator audit | research-only complete, rejected | `docs/specs/post-block-causal-discriminator-audit.md` | useful precision, top15 precision, candidate pressure | improve labels or add score/rank trajectory before next model |
| Post-block experiment suite | research-only complete, selected delayed confirmation target | `docs/specs/post-block-experiment-suite.md` | holdout precision lift, candidate pressure, target selection | replay `top15_and_tradable_120m` delayed confirmation candidate |
| Post-block delayed confirmation replay | research-only complete, rejected | `docs/specs/post-block-delayed-confirmation-replay.md` | post-entry return, MFE/MAE, chase risk | do not continue as entry policy; move decision point earlier |

## Governance

Coverage authority provisioning: `docs/specs/coverage-authority-provisioning.md` — verified Windows restore point, separate non-admin signing principal, ephemeral RSA-CNG key generation and public-only verification in production evaluator/controller; no shared coverage HMAC fallback; provisioning alone never certifies evidence or enables a model.

Certified rule-champion score policy: `docs/specs/certified-rule-score-policy.md` — independent bounded score hook shared by monitor/replay, disabled without signed descriptor-bound authorization; legacy ranker remains unchanged; full forward portfolios still required.

Scheduled export latency isolation and loop health: `docs/specs/scheduled-forward-evidence.md` — separate hourly evaluator-owned export; minute collector never scans training for export; morning report distinguishes proxies, authorization and unverified live consumption. Full loop NOT_CLOSED pending independent portfolios and live receipts.

Frozen full-policy paired replay: `docs/specs/paired-full-policy-replay.md` — independent full BUY/SELL accounts and bounded overlay parity; unsigned history never promotes, inactive live ranker blocks preflight.

Negative-day rebound score audit: `docs/specs/negative-day-rebound-replay.md` — maximum closed-archive diagnostic ablation; no production relaxation.

Immutable training snapshots: `docs/specs/scheduled-forward-evidence.md` — content-addressed pre-holdout datasets; pinned trainer reads and digest validation, no replacement of active reader files.

Independent portfolio confirmation intake: `docs/specs/independent-portfolio-confirmation.md` — phase-by-phase signed evidence recomputation; missing/failed inputs block rollout, no proxy promotion.

Rocket capture and rule ablation: `docs/specs/rocket-capture-ablation.md` — research-only, maximum-period matched-trade measurement and isolated rule-only replay; no automatic production promotion.

1. Follow `docs/specs/spec-first-workflow.md` for every non-trivial change.
2. Any new live decision path needs a feature spec, a rollback switch, and a replay acceptance rule.
3. Shadow-only instrumentation may ship before replay when it does not alter BUY/SELL behavior.
4. Evaluator findings may create hypotheses automatically, but production changes still require replay evidence.
5. ML/RL changes must report effect on the bot objective, not only on surrogate PnL metrics.

Order flow for bounded market execution: `docs/specs/order-flow-execution.md` — offline diagnostic complete, not approved for production; finite spot capture verified.

Leader mission re-audit: `docs/specs/leader-mission-reaudit.md` — complete corrected raw22:00-close early/coverage/selection and leader accompaniment audit; fixed hypotheses not promoted.

Leader trend continuation: `docs/specs/leader-trend-continuation.md` — completed maximum-period causal soft-exit replay: held-time component gain, overall mission trade-off; production unchanged.

Mission-aligned learning cycle: `docs/specs/mission-aligned-learning-cycle.md` — verified public universe transport and fresh collection; common mission targets, separated models, audited replay and bounded forward shadow.

Feature-source financial ablation: `docs/specs/binance-demo-feature-source-ablation.md` — preregistered maximum BTC/ETH archive proxy-flow CatBoost comparison; daily shared-cash net PnL, research only, no live promotion.

Forward public Spot flow dataset: `docs/specs/binance-demo-public-flow-dataset.md` — finite credential-free Demo aggTrades/top20 capture; no execution or profitability claim.

Demo ambiguous-send recovery: `docs/specs/binance-demo-ambiguous-recovery.md` — durable bounded GET retries, no unknown BUY resend and current-cycle protection/status ownership; no live restart or policy relaxation.

RL direction/control experiment: `docs/specs/binance-demo-rl-direction-experiment.md` — max519 causal candidate screen,15/60m CatBoost/GRU forecasts and frozen-encoder myopic/PPO/exit ablations; research only, reused historical holdout, no promotion.

Native intrabar execution refinement: `docs/specs/binance-demo-intrabar-execution.md` — same-source1m/1s compatibility gate before frozen RDE-1 TP/SL replay; immutable evidence, no source substitution or promotion.

Historical trade resolution probe: `docs/specs/binance-demo-historical-trade-resolution.md` — bounded audited Demo aggTrades availability, guarded minute parity and first-touch diagnostics for three unresolved windows; no PnL repricing or promotion.

Frozen execution-order sensitivity: `docs/specs/binance-demo-execution-order-sensitivity.md` — full168 TUNE/TEST portfolios under stop-first/target-first conventions with frozen RDE-1 policies, baseline parity and risk-lock equivalence; counterfactual research only.

Complete intrabar ambiguity census: `docs/specs/binance-demo-intrabar-census.md` — all sealed EOS-1 cases, audited Demo1m and separately labelled checksum-verified official archive1s refinement; data diagnostic only, no PnL repricing or promotion.

Public research request commitments: `docs/specs/binance-demo-public-request-commitments.md` — pre-redaction GET descriptor hashes for exact native/archive provenance with COOKIEUSDT; research-only, legacy failures preserved.

Native-minute portfolio replay: `docs/specs/binance-demo-minute-portfolio-replay.md` — frozen full-history financial recomputation, native Demo1m, explicit within-minute scenarios and post-decision bounded data collection; no orders/training/promotion.

Trade-aware execution repair: `docs/specs/binance-demo-trade-aware-replay.md` — separate MRP-2 trade-only price aggregation, empty-minute nonexecution, causal holding deadline and frozen full-history replay; completed forward-flow integrity audit; no live changes.

Bounded flow audit: `docs/specs/binance-demo-flow-audit-streaming.md` — 64KiB decompression reads, bounded JSONL and retained incomplete-audit incidents; data diagnostics only.

Memory-bounded replay continuation: `docs/specs/binance-demo-replay-memory-continuation.md` — verified prior results, no neural policy loading, cumulative native GET quota and explicit new read-only window; no trading changes.

Receipt-time flow direction: `docs/specs/binance-demo-receipt-flow-direction.md` — causal Demo trade/book CatBoost ablation at5/10/30sec with gap masks, fixed chronological splits and calibrated diagnostic intervals; no financial or production claims.

Receipt-flow financial replay: `docs/specs/binance-demo-receipt-flow-portfolio.md` — shared-cash microprice/CatBoost portfolios, delayed as-of quote execution, Decimal accounting, complete calendar PnL and frozen risk/cost sensitivity; conditional simulation only.

Receipt-flow journal recovery: `docs/specs/binance-demo-receipt-flow-journal-recovery.md` — bounded durable gzip members, verified partial-write rollback and outcome-independent reuse of sealed portfolios after storage failure; economic policy unchanged.

Receipt-flow bounded memory: `docs/specs/binance-demo-receipt-flow-memory.md` — lazy lossless forecast rows, one prediction vector and four-chunk quote cache with original financial engine and full journal parity; failed parents retained.

Continuous Binance Spot Demo: `docs/specs/binance-demo-phase4-baseline-policy.md` — planned permanent worker, separate entry admission, continuous reconciliation and position protection, certified daily PnL and separate real-account decision.

Continuous Demo lifecycle checks: `docs/specs/binance-demo-phase4-baseline-policy.md` — implemented check coordinator with separate policy admission, independent account/protection/market checks and no order sender; live integration pending.

Continuous Demo read verification: `docs/specs/binance-demo-phase4-baseline-policy.md` — signed account and public market observations, read-only pilot ledger continuity, and durable GET-only checks before execution integration.

Demo learning trades: `docs/specs/binance-demo-learning-trading.md` — independently admitted protected samples, legacy exposure reconciliation and cycle-scoped training data.

EXP-03 selection: [frozen six-phase protocol](specs/binance-demo-exp03.md).

EXP-04 cross-project research inventory: [scope and verification](specs/binance-demo-exp04.md).
EXP-04.1-R post-review sensitivity checks: [missing outcomes and universe](specs/binance-demo-exp04-review.md).
P3 inter-exchange rejection pilot: [Bybit to Binance](specs/binance-demo-p3.md).
EXP-F01 market-neutral weakness: [registered research protocol](specs/binance-demo-exp-f01.md).
EXP-F04 attribution: [paired futures leg audit](specs/binance-demo-exp-f04.md).
Signal progress and agreement: [cross-project Binance Spot audit](specs/signal-overlap-audit.md).
EXP-F02 funding screen: [short portfolio diagnostic](specs/binance-demo-exp-f02.md).
P0 futures data audit: [frozen lifecycle and capital replay](specs/binance-demo-exp-p0.md).
