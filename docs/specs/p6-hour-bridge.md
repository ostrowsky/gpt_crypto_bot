# P6 and hourly continuation, 2026-12-25

Offline diagnostics only. No Telegram, orders, promotion or portfolio sizing.
Freeze before scoring. Use all 659 archive identities, monthly spot hours from
the minute inventory plus available completed days through Dec 25 UTC
(one additional day on resumption Dec 26, before scoring). Drop off-grid
timestamps, nonfinite values, nonpositive prices and negative volume.
Split gaps, discard incomplete four-hour groups, warm 61 UTC days.
Recompute production P6 features, 12h confirmation and extended exits.
Common base adds hourly EMA retests using strategy checks, monitor score
with neutral absent ranker, UTC open and rolling 24h range. This isolates
mechanisms, not exact live replay (no 15m, other modes, ML or account gates).
One hourly track per symbol, next open, 1.8 ATR closing trail, 10 bars or
volume exhaustion. P6 independent. Same timestamp collisions use P6.
A clear stale watch on expiry, retaining six-bar spacing.
B ignore exhaustion above rising fast EMA, other stops unchanged.
C score 24 instead of 34 within 24h of a net profitable hourly exit.
D separate opportunity on first close above previous 24h high after a
one ATR pullback in prior 12h, rising EMA, above EMA, volume >= average.
E defer hourly exit while confirmed P6 is active, until P6 ends or hourly
close falls below entry. Test individually and ABCDE. No future matching.
Use swing_cycle.swings and the hit conditions on UTC close boundaries in hours (24h
tolerance, 80% retained, 15bp each way, first log third, 4 days and
max(8%,4 daily sigmas)). Count unique legs once, unknown tails separately.
Require more unique cycles, no loss of early coverage, precision or mean
net in each of pre-2024, 2024-25 and 2026. Periods reused, no holdout.
TH-01 through TH-12 apply. Any failure retains offline status.
Periods use entry date for precision and closed trade return, leg start
for coverage. Unknown exits do not count toward average returns. Classify
entry precision only on resolved labels and exits. Recompute cached events
on new input timestamps. No order or production settings changed.

## Diagnostic verdict, Dec 26

19,922,431 hourly rows from Aug 17 2017 through Dec 25 2026, all 659
symbols with signals, 647 with resolved legs. 46 unavailable files on
six symbols. Each of six older series excluded 43 off-grid hours.
Unique cycles / 14,560 legs and mean net percent / closed signals:

| Rule | Cycles | Mean % | Closed |
|---|---:|---:|---:|
| Base | 696 | -0.369 | 104205 |
| A | 1219 | -0.445 | 122895 |
| B | 697 | -0.373 | 103601 |
| C | 697 | -0.376 | 108203 |
| D | 747 | -0.450 | 327259 |
| E | 718 | -0.381 | 99625 |
| ABCDE | 1384 | -0.491 | 283895 |

All rejected. A added 537 and lost 14 base cycles. ABCDE added 706
and lost 18. Neither maintained mean net in 2024-25. B and C tied
base cycles in 2026. D and E lowered full-history mean net.
Entry dates and leg dates can straddle year boundaries. Reproduce with
p6_hour_archive.py then audit_p6_hour_bridge.py; use fresh events when
changing strategy logic. Runtime CSVs are local only.
