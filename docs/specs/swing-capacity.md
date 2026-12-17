# Swing ranking and capacity on 659 pairs

Frozen 2026-12-17 before replay. Offline only. TH-01 through TH-12.
No live trades, Telegram or CLX. Stop the runner for rollback. Require
forward validation on actual candidates with risk controls before any
promotion. These dates have been examined repeatedly.

## Design

Use the entire verified swing-lifecycle UP universe and its uninterrupted
four-hour segments, including inactive pairs and pairs without a setup.
Primary reference is immediate UP. Repeat all 32 combinations with the
previously specified 12h confirmation, repricing BUY and stops. Reuse
the original independent UP cooldown even after a sale or rejection.
No AW-specific gates. Compare against the separate matching reference
in each family. Measure all entries including false positives.

* A. On each four-hour scan rank simultaneous eligible BUY candidates
  by 24h log return in daily SD plus half the signed 48h path efficiency
  plus the mean close location over 12h minus 0.5. Keep the top two.
  Break ties by original confirmed-recovery priority and then symbol.
  Evaluate all pairs with valid histories, no cross-time quota.
* B. When all ten slots are full allow one replacement per bar. Among
  positions at least 24h old with negative strength and last close below
  their cost-free buy price, sell the weakest if a new candidate has
  strength at least 1 point higher. Use only prior closes to decide.
  Execute both legs at the open with costs. No same-bar round trips.
  Regrade the displaced position at its actual sale.
* C. Simulate independent notices. Every original UP event is a WATCH
  for confirmed mode. Count only selected BUYs after confirmation and
  any E/A gate. In direct mode show selected BUYs. Follow each notice
  to its own exit irrespective of funding or later rotation. Never
  credit its returns to cash. Without C show only funded executions.
  Track incremental, lost and duplicate cycles. No messaging.
* D. Demand exhaustion. Retain the patient stop but exit earlier on a
  closed bar after max(6%,3 entry SD) closing gain and within one SD
  of the running high, with >=3 of declining up-volume (12h vs prior
  12h), lower signed price efficiency (24h vs prior 24h), upper wick
  >=40% of range and decelerating 12h log momentum. Volume on up bars
  is a proxy. Execute on next open. Also compare fixed-entry effects.
* E. Predict an early entry (not the subsequent exit) using all known
  UP candidates, including false signals. Positive labels are the
  original 7,909 unique early legs and any repeated hits on them.
  Train annual expanding L2 logistic through January 2024 using only
  labels known by each boundary, after swing reset and sale. Require
  300 rows and 10 per class. Use the seven swing-refinement features,
  original recovery flag, strength, close location and up-volume share.
  Top training quartile passes. Missing fit abstains. Freeze at 2024.
  Apply E at the initial event before confirmation. E precedes A.

## Controls and gates

Use same-window swing-lifecycle objective. At least four days, 8% and
4 daily SD with 2.5 SD reversal. Buy by the first crossing of 1/3 log
gain and within that price band. Profitable sale from same position
within 24h of closing top with >=80% price amplitude retained. Count
unique symbol/peak pairs. Exclude missing sale and unresolved legs
from timing. Max history, pre-2024, 2024-25, 2026 and continuous 2024
onward, each with independent starting cash. Exact random expected
unique cycles for filtering, same monthly counts, entry clock and exit,
before funding limits. Supplement A with matched per-scan counts after E.
No claims of profitability from alert returns or model quality.

10,000 USDT cash, ten slots at up to 10%, 15 bp per side. Also replay
at 30 bp and with interrupted positions written off. Otherwise mark
at last close. Use the BTC benchmark of swing-lifecycle. Require in
both late windows >=100 resolved, more unique cycles and higher
precision versus matching funded baseline, plus better than monthly
random pre-capital precision for filtering. Screen notice timing and
funded timing separately. Economics requires funded timing, positive
net above reference and BTC even under stress and <=25% drawdown.
Report negative and insufficient results. No automatic activation.

## Recorded evidence

Run pyembed/python.exe files/audit_swing_capacity.py after swing-lifecycle.
Outputs in .runtime/swing_capacity_20261217. Cross-checks matched both
original books and entry grading, including stress. The two clocks use
different references. C changes reporting only. Each clock has 16
distinct capital policies. No evidence of forward profitability.

* 2017-08-17 to 2026-12-16, 659 pairs, 15,027 trends. Shorter external
  histories end by Nov 4. 657 pairs had UP events and 647 confirmed.
  Training inputs contained 8,478 early tickets on 7,909 unique rises
  among 70,092 known tickets. E fits became available in 2020.
* Direct UP booked 56/3,650 resolved fills. Confirmed booked 75/3,159.
  Confirmed A 66, B 78, D 73, E 52. BD gave 86/4,744, net -90.13%.
  Best full net among all books was confirmed E, -61.36%. All five
  gave 98/5,120 direct notices with 54/3,045 funded and 52/2,354
  confirmed notices with 44/1,970 funded. Neither passed economics.
* Confirmed C had 586/24,246 resolved, adding 511 cycles without
  changing the book. Of 3,655 early legs, 1,886 sold over a day early,
  435 late and 748 in time with insufficient retention or profit.
  Diagnostic counts use the best grade per peak, then nearest sale.
  Confirmed D alone passed both late timing screens on funded trades
  but gave 529 vs 586 cycles before funding over maximum history.
  The December 6 TRX example remained unresolved. Confirmed A after E
  ranked it seventh of seven. No deployment or notification changes.
