# P6+A cascade follow-up, 2026-12-26
Freeze before results. Same 659 pairs and maximal completed UTC history
as p6-alert-cascade. 2017-18 warm-up, annual expanding forecasts 2019-25
and 2026 through Dec 25. Uncapped, identical underlying ABCDE exits and
fees. Raw ABCDE is the denominator, protected cascade the parent.
Pass if false (resolved outside first third) falls >=50% and >=95% of
original unique full cycles survive overall, in 2024-25 and 2026.
Report new cycles separately. Also compare against parent. Diagnostic
only, reused periods, no production change or portfolio claims.
A specialist early classifiers for original P6, reactivated P6+A,
24h breakouts and residual hourly candidates. Keep top 98% of each
P6 group and top 35% hourly using past training scores.
B full-cycle classifier. Protect P6A and retain top 35% hourly.
C retain parent high confidence (>=0.18) and P6A immediately.
For other hourly candidates admitted by parent check 1,2,4 closed
hours for close above initial fill and preceding close. Reprice at next
open, require still active. Regrade time, price third and net independently.
D reject likely false breaks (close below prior 24h high within four
hours for breakouts, below entry for others). Protect P6A, keep top
35% hourly by survival probability.
E parent, one hourly alert per symbol per rolling 48h from last alert,
always allow P6A as escalation. Suppressed alerts do not count as cycles.
Joint: specialist P6 gate, hourly rank 25% A, 60% B, 15% D.
Top 25% immediate, next 25% subject to C, apply E last.
CatBoost prior resolved samples only. Features from closed bars plus
currently active P6, recent watch history and source. Percentiles
computed on train only. No account limits. TH-01 through TH-12.

Joint composite percentile uses prior annual predictions, raw weighted
score in the initial year. Source is defined by simultaneous original
P6 entry, other P6A, close over previous 24h high or remaining hourly.
The recent history feature measures time since prior confirmed P6A.
For single-class training subsets pass candidates through. Attribution
by original alert year. Matched random controls preserve P6A and thin
remaining alerts without replacement by month. The protected parent is
an alternative comparison, not the raw population.

Verdict, 2019-2026: of 242138 false alerts and 1382 unique cycles, B
retains 110176 false and 1331 cycles. Passes the two raw retention
criteria. A/C/D/E/joint retain respectively 109974/133463/110130/
121992/85017 false and 1290/1330/1284/1283/1275 cycles. No promotion.
B keeps fewer early legs than random, and loses on average after costs.
After reviewing results, also audit B80 (top fifth hourly) against
the previous protected parent. It retains 1290/1355 parent cycles but
only 267/286 in 2026, so fails stability. Not an independent test.
Run audit_p6_five_filters.py after audit_p6_alert_cascade.py.
