# Opportunity cost of confirmed swing exits

Offline follow-up to the frozen P6 signal checkpoint, 2026-12-17.
TH-01 through TH-12. Keep all confirmed WATCH and BUY timestamps,
prices, universe and independent P6 signals. Do not reinterpret P7
as a change to the notification model. No deployment or messaging.
Run pyembed/python.exe files/audit_swing_opportunity.py after
swing-progression. Stop offline job for rollback.

## Mechanism and one prospective comparison

P6 gained 115 strict independent cycles over P0 but the account missed
264 original fills and substituted 208. Measure the separate delays
from waiting for an 80% rebound after deep overshoot (R) and waiting
for 12h structure on profitable ATR triggers (H). Two removal controls
isolate each branch against P0 and P6 on all windows. Record additional
exposure in four-hour bars, filled names and gains and losses. Keep the
same 659-pair historical cohort, including breaks and inactive pairs.

Test P7 on the common account only. Use P6 unless another confirmed
buy would be blocked by ten active positions or no cash. Close only
a position whose original P0 stop has already fired and which is now
in a grace period. Prefer H since it contributed fewer extra cycles
per changed signal in the preceding study, then oldest stop then
symbol. Never sell a current holding for a duplicate signal on that
symbol. At most one sale for each incoming candidate, at the same
open, charge both sides, preserve original order. Regrade at actual
sale. No access to remaining time to future exit or future quality in
the release decision. No alterations to stop thresholds.

Use the exact five swing-progression windows. 10,000 USDT, ten
positions at 10%, 15 bp each side and double costs with an additional
write-off sensitivity for interruptions. Reconcile P0 and P6 to the
prior ledgers. Measure strict full cycles and precision as defined
in swing-progression. Separate notification quality, outcomes at fixed
original entries, and actual funded entries. Ignore unknown timing,
include terminal marks for account outcomes.

Retain P7 for research only if, in 2024-25 and 2026 separately, it
has >=100 known fills, no fewer full cycles or lower precision than
P6, better net and stress, no worse drawdown, and no fewer cycles
over full history. Also require positive net over BTC and P0 including
stress and write-off with drawdown <=25% for any economic screen.
No additional parameter search after results. Forward actual-candidate
validation with risk controls is required before changes.

## Evidence

For 2017-08-17 through 2026-12-16 the P0 reference had 586
independent cycles. R alone gave 687 and H alone 600. P6 gave 701.
On the common book P6 used 931 extra four-hour position bars for R
and 1,609 for H. P6 had 81 strict cycles on the original buys and
77 on its actual fills, versus P0 at 75. P7 made 162 releases and
improved full-period net from -84.14% to -61.46% with 81 cycles.
2024-25 improved from 21 to 22 cycles, but 2026 regressed from
16/518 to 13/523. Reject P7. No economic screen passed. Keep P6 as
an independent signal research checkpoint. No live change. Generated
artifacts stay under .runtime/swing_opportunity_20261217.
