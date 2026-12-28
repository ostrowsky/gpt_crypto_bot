# P6 full Spot audit
Frozen watchlist, one series per pair, download public Binance Spot 4h
klines from inception through a common UTC decision bar. Latest open
only for execution. No stitching across gaps. Use production advance,
all simultaneous and repeat tracks, no allocation filters. This is
conditional on current survivors. No policy or parameter selection.

Score closed multi-day legs using audit_swing_cycle.swings and hit:
at least 24 bars, log rise >= max(log(1.08), four daily sigmas),
confirmed by 2.5 sigma drawdown. Entry within first third of log move
before first crossing, exit within six bars of peak preserving >=80%
of the rise with positive return after 15 bp per side. Count unique
legs and signal precision separately. Right censor unresolved outcomes.
Compare to same-asset random eligible bars with identical exit logic
and same-time equal-weight basket. Report year splits and month-cluster
uncertainty; historical diagnostics only, no untouched holdout.
Maximum history test; no live gates, notifications or orders.
Canary check data and event invariants. Rollback by reverting offline code.

Run audit_spot542.py fetch, then run, then report_spot542.py in the
embedded interpreter. The local cut.txt and npy inputs fix a reproducible
snapshot. The report includes coverage.csv with input hashes, trades.csv,
trends.csv, and controls.csv (row 0 is actual, 1 through 20 are random).
Controls sample without replacement within symbol, segment and UTC month.
Coverage counts unique legs with closed trades. Precision counts scored
entries, excluding unresolved legs and unsold entries. Market comparison
requires both endpoints on one segment and excludes USDTUSD and the target.

2026-12-28 12:00 UTC snapshot: 542 series, 3,638,611 bars, 509 warmed
at some point, 495 with entries. 3,020/12,132 distinct legs caught early
and 552/12,132 complete. 3,128/19,906 scored signals early, 552 complete.
20,115 closed, +0.201% mean net vs -0.818% over 13,109 since 2024.
No statistically demonstrated positive overall mean or deployment change.
