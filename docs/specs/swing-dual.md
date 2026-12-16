# Combining the AW + S core with a quiet recovery specialist

Registered 2026-12-16 before replay, TH-01 through TH-12. Historical proxy.
Reproduce S from [swing-capture](swing-capture.md) without changing its
classifier or loosening its threshold. TRX in December is a known design
example. Never claim it as independent evidence. Use no ticker-specific
parameters. Compare three ways to deliver extra coverage: independent
alerts, a shared account and a ring-fenced reserve.

## Signals and allocation

* Specialist is a separate rule-based model. Require 60-day daily log SD
  <=3%, a decline of >=3 daily SD between the preceding week's highest
  close and the last 48h lowest close, then a rise of 0.25 to 1.5 SD from
  that low. Close must exceed the previous 12h highest close and bar low
  must be higher than the previous low. Trigger only on a new transition.
  Evaluate first at next open, use the same patient exit and 24h cooldown
  as core signals. No symbol, cap or volume exception. A second variant
  waits one more 4h bar and requires both higher close and higher low,
  then enters next open. Both use the common cycle definition.
* WATCH: take the union of original core fills and independent specialist
  notifications. Never assign alert PnL to the core. Deduplicate cycles,
  quantify incremental full and early cycles, unknowns and notification
  rate. Separate the specialist's standalone funded results.
* Trade both in chronological order. Liquidate before buying. Core gets
  first choice on simultaneous requests and keeps its usual adaptive
  weights. No duplicate symbol across models. Never evict an existing
  position to make room. Respect one day between starts across owners.
  Shared account: 10 slots and cash pool, with optional satellite limits.
  Test unrestricted 10% orders, at most two 5% orders, and one 2.5%
  order. Use actual holdings for correlation. Also test a 90%/10%
  initial capital split with 8 core and 2 specialist slots, no transfers.
  Size each specialist position at half its sleeve and core positions
  relative to core equity. Compare a 10-slot specialist alone at 10%.
* Original source streams remain independent of portfolio rejections.
  Attribute PnL by actual fills. Count original core starts displaced and
  newly captured or lost full cycles relative to core. Rerun continuous
  portfolios excluding TRX orders while keeping market features intact.

## Additional exploratory gate

After viewing the static portfolios, test one more rule for both streams.
Maintain all independent recovery alerts. Fund at most two 5% positions
when the mean return of at least 10 closed hypothetical recovery trades
in the preceding 90 days is positive after the reference cost. Use all
eligible independent proposals, including blocked ones. Exclude exits at
the execution clock or later. Reset history at block boundaries. Freeze
the same signals under stress. This post hoc rule cannot be confirmatory.

## Timing, verification and rollback

Maximum 105-pair closed spot archive from 2017-08-17 to 2026-12-16 20 UTC.
Same discovery BTC blocks, 81 continuous pairs for late 2024–25, 2026
and continuous 2024 to cutoff. Cache must match frozen capture inputs.
10,000 USDT, 15 and 30 bp per side. No leverage. Censor unresolved
signals, mark final positions for equity. Score only confirmed >=4 day
rises clearing 8% and four SD. Require entry before the first third
crossing and inside its log-price range, profitable same-position exit
within one day of the high retaining >=80% of the trough-to-peak rise.

Verify reference parity, causal prefixes, conflict priority, reserves,
no future execution on missing bars, costs, exposure and union counts.
For a trading shortlist require >=100 resolved fills, more completed
cycles, net above core and cash including stress and drawdown <=25%
in both late windows. Report BTC and results without TRX separately.
Reject failures and flag small samples unknown. Different rules on
previously researched history and survivor selection are exploratory.
No live changes, Telegram sends or capital allocation. Roll back by
stopping the offline script. New actual-candidate forward evidence and
shadow/canary guardrails are needed for production.

## Replay evidence

Run `pyembed\python.exe files\audit_swing_dual.py` after the capture
replay. Local output goes to `.runtime/swing_dual_20261216`. The four
control windows reproduced S. Over the 2024–26 continuous window the
core had 74 early entries and 23 complete cycles out of 1,939 eligible
trends. Another 505 confirmed notifications (504 resolved) raised union
coverage to 164 early and 47 complete. The full-cycle rate per resolved
signal was 4.80% vs 4.84% originally. Excluding TRX orders gave 42 vs
21 complete cycles. The December 6 TRX signal remained unresolved.

Core returned 71.16% with 24.65% drawdown. Confirmed shared returned
17.23% with 40.91% drawdown. With one 2.5% supplemental slot the result
was 57.52% with 22.07% drawdown and 26 complete cycles. The 90-day
confirmed gate returned 44.09% and skipped the December 6 TRX recovery.
All 12 alternatives failed the two-window shortlist. Keep alerts as an
offline hypothesis. No evidence here establishes live profitability.
