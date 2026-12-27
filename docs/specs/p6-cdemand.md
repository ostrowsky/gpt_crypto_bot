# C demand isolation
Offline only. Freeze p6-cflow inputs, F, costs, exits, event denominators,
pre-2024 real and 20 synchronous sign histories. One group one vote,
C1 baseline. Rank within complete names using last six closed perpetual
bars and previous six, spot, OI lagged 4h. Ties split. No capacity limits.
1 Add 24h change of buy share to C percentile, preserving missing C1 mass.
2 Substitute median six bar buy shares less positive terminal spike
above prior five median. Also measure spike alone.
3 Substitute count of positive spot/perp imbalance, return and OI change.
Contrast rising price with buying and falling OI vs growing OI.
4 Diagnostic on every arm: early entries with remaining upside >=30/60/100%
and corresponding full cycles. Never rank on future amplitude.
5 Route to top C plus change among covered if >=2 else original C1.
Control for availability with same branch and C alone. Joint uses
mean of three votes in this route, with same amplitude checks.
Repeat on exactly two complete names per eligible group (highest C,
sid breaks shortlist boundary ties), same coverage for null. Secondary
only. Require positive net, lifts in net and hits vs C1, uniform and
availability control for routed rules, preserve all three large rates,
>=16/20 wins vs null lifts, positive net lift after dropping best year
and five strongest groups, >=80% positive monthly bootstrap, maxT <=.05
over net and hit contrasts. Report market, F, shared signs, null drift.
No holdout claims.

## Results and reproduction
Run pyembed/python.exe files/audit_p6_cdemand.py with prior p6-fcoin inputs.
659 identities, 405 before 2024, 9372029 hours from Aug 2017. 381 groups,
9161 names, 3565 complete vs 1800-2186 synthetic. Valid net/early/hit
354/336/334 groups. Percent net/early/hit, wins vs C1 net/hit.
Uniform .771/17.232/2.818, F 1.420/18.173/2.456, C1 1.591/19.494/2.695.
Change 1.551/19.816/3.094 6/16. Steady 1.510/18.824/3.393 7/19.
Spike 1.614/20.089/2.994 7/16. Mechanism 1.918/19.643/2.844 18/12.
Opening 1.571/19.643/2.395, closing 1.536/18.304/2.695.
Route .853/17.163/3.194 1/9. Availability 1.232/16.518/4.042.
Joint 1.859/17.857/4.192 11/16. Market .513. Joint null mean .206
vs .009 C1. Synthetic common sign plus individual residual signs with
logcosh correction, flip buy side on reversal, fixed volumes and OI.
Not exchangeable with real groups. Matched pair diagnostic 309 groups,
304 net and 298 hits, joint .432/3.691 vs C1 .432/4.027 net/hit.
Large30/60/100 joint 10.565/3.423/.744 vs C1 11.012/4.018/1.190
and mechanism 12.054/4.762/1.637. Full100 joint and mechanism one each.
After five largest lifts joint -.652 pp and mechanism -.138 vs C1.
All rejected. Minimum adjusted p .7499. No changes to live signals.
