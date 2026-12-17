# AW + S winners, missed legs, quiet alerts and exits

Offline study, 2026-12-17. Freeze before testing. TH-01 through TH-12.
Use swing-path and swing-selection archive hashes without new downloads.
All periods already examined. This is not a fresh holdout. No CLX,
notification or live changes.

## All 32 subsets

Reference is the frozen AW + S stream, adaptive weights, actual symbol
conflicts, cash, ten slots, 10,000 USDT, 15 and 30 bp per side. Preserve
the initial order of proposals and their lockouts. Score actual fills.
Unknown and interrupted positions are marked but excluded from timing.
Split pre-2024 discovery at the original BTC blocks, run separate
2024-25 and 2026 windows and continuous 2024 onward. Chain discovery and
continuous results at 2024 to report maximum history. Compare to BTC.
Require a unique completed rise >=4 days, >=8% and 4 SD, reversal 2.5 SD,
entry before first crossing of one third of log gain and inside it,
profitable same-position exit within a day of peak keeping 80% of gain.

* A. Study best original fills by net USDT contribution. Learn a
  pre-entry signature of >=10% net winners from resolved original
  discovery fills closed within 30 days. Use a regularized logistic
  model on volatility, normalized ATR, momentum, volume ratio, trend
  efficiency and drawdown. Keep scores at or above training median,
  otherwise abstain. Show out-of-period error vs prior and concentration.
* B. Assign each confirmed rise the furthest stage reached by an
  executable early candidate. Trace missing price, no original setup,
  regime, utility, risk, smooth continuation, portfolio blocking, unknown
  and captured. Save a per-leg ledger. For a causal intervention admit
  near misses from AW with regime and risk passed and utility margin
  [-0.005,0), or smooth with probability margin [-0.05,0). Never use
  future labels for admission. Original proposals have priority.
* C. Confirmed quiet recovery as in swing-dual. Simulate alerts on their
  own clock outside positions held or bought by the portfolio. Apply D/E
  to virtual sales too. Count unique union cycles, extra signals and
  unresolved cases. Never fund or add alert returns to the account.
* D. At a profitable patient stop estimate chance of a return to the
  prior closing peak within 48h. Learn from external broad stop events
  using drawdown, profit, momentum, trend efficiency, age and volume.
  If probability >=50%, wait up to 24h for recovery. Exit earlier if
  recovered, back to breakeven, or a further 1 log SD below trigger.
  Exit on next open. No extension of losing stops.
* E. After peak gain >=max(6%,3 log SD), exit next open on lower
  highs and lower lows across successive 12h blocks with either fading
  up-volume or negative 12h relative strength against BTC. E takes
  precedence if D is also active. No future bar may inform decisions.

## Checks

Annual expanding fits using known outcomes before January 1, 30-day
embargo A, 48h D. Freeze January 2024. Minimum 150 A rows and 300 D
rows, >=10 positives and negatives. Standardized features clipped at
four SD, fixed L2 logistic regression. No tuning. Independent external
spot check C and applicable exit rules over all available non-design
pairs. AW-specific gates and risk engine stay on their eligible population.
Compare filtered entries with expected unique cycles of a random same
count from the same proposal pool by month and exit. Compare paired
exit changes on frozen inputs as well as actual account replays.

For notification research require more unique complete cycles AND
higher precision than reference with >=100 resolved in each late
window. For money require actual portfolio improvement in both measures,
positive net above reference and BTC including stress, <=25% drawdown.
No in-sample or historical result permits deployment. Forward actual
candidates and guardrails required. Stop offline runner for rollback.

## Recorded evidence

Run pyembed/python.exe files/audit_swing_refinement.py with the frozen
swing-path, swing-selection and upstream caches. Outputs in
.runtime/swing_refinement_20261217 are disposable. The script asserts
source parity, baseline account parity, the C union and external controls.

* 2017-08-17 to 2026-12-16 UTC, chained windows, 4,135 completed rises.
  Baseline 42 full cycles, A 21, B 57, C 83, D 37, E 35, ABCDE 45.
  BC found 95, including 57 funded. Highest count among 32 inspected
  combinations is descriptive. It is not independent selection evidence.
* 2024 onward, 1,939 completed rises. BC found 52 vs 23 baseline,
  precision 4.12% vs 4.84%, net 28.64% vs 71.16%, drawdown 33.94% vs
  24.65%. C alone added 24 distinct cycles via 505 virtual signals
  without affecting the book. Its combined precision declined in 2024-25
  and improved in 2026. A excluded all five largest contributors.
  D reduced forecast Brier error from 0.184 to 0.149 on 9,856 external
  stop observations but lost seven original full cycles and added one
  in the main continuous replay.
* Of 593 other archived pairs through 2026-11-04, 554 had usable
  windows after warm-up and 296 generated C signals. Across 10,462
  confirmed trends in this group C produced 68 full cycles,
  CD 47, CE 57 and CDE 44. D uses earlier external labels for fitting.
  This is not an untouched population. Original AW gates do not transfer.
* 23 variants rejected, 8 unknown due to insufficient resolved funded
  entries, one reference. No promotion. Fixed gate ordering assigns
  the furthest stage, not a unique counterfactual cause. The 2026 TRX
  example informed design and its December 6 alert was unresolved.
