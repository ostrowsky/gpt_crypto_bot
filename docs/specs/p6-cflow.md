# C with futures demand
Offline extension of p6-fcoin. Reuse exactly the same pre-2024 groups, exits,
costs, missing outcomes and 20 synchronized sign histories. No deployment.
One equal event per group. Frozen F control only, C pair baseline.
1 C first slot vs second and pair by year, state and amplitude.
2 C plus mean rank of shallow depth, log rebound per bar from last trough,
and proximity to subsequent high (18 closed bars). Show components separately.
3 C plus average percentile change in perpetual buy share over adjacent
4/12/24h windows. Show each window.
4 C plus weakest of spot and perpetual 24h buy imbalance and log OI change
over 24h lagged 4h, ranked. Proxy only. OI fixed in simulations.
5 Shortlist top four C including ties and pick two by perpetual share.
Joint uses recovery shortlist, mean of demand level, dynamics and agreement,
one slot. Missing votes neutral. Two-stage methods preserve original slot
mass of unavailable names, rerank only covered shortlist. Repeat on complete
and uncovered strata with >=2 names. Matched uniform, C and F comparisons.
Require positive mean net, better net and full cycles vs uniform and C,
no lower large30, positive net contrasts excluding best year and top five,
80% positive month bootstrap, beat >=16/20 null contrasts, adjusted p<=.05
(shared month signs across net and cycle comparisons). Exploratory only.

## Reproduction and verdict
Run pyembed/python.exe files/audit_p6_cflow.py after p6-fcoin caches.
659 identities, 405 observed, 9,372,029 hours from Aug 2017 through 2023.
381 groups, 9161 names. Net/early/hit complete groups 354/336/334.
Percent net/early/hit, then wins vs 20 null C contrasts net/hit.
Uniform .771/17.232/2.818. F 1.420/18.173/2.456. C 1.104/18.899/2.470.
C1 1.591/19.494/2.695 18/15. C2 .618/18.304/2.246.
Recovery 1.144/16.121/2.395 14/10. Changes .921/18.006/2.320 7/5.
Agreement 1.151/17.783/2.769 10/14. Stage 1.116/18.936/2.246 8/2.
Joint 1.409/17.312/2.545 15/14. All rejected, minimum adjusted p .8442.
Joint minus C +.304 pp (80% month interval -.339 to .979), -.458 without
top five; market same bar .513%. Large30 joint 10.615 vs C 11.086%.
C1 beats C2 except 2023 and except state 3. Joint null mean -.056%,
range -2.412 to 2.671%, different event and OI coverage, no exact null claim.
3565 fully covered, 3542 in 309 groups with >=2, 298 net/288 hits.
Reranked there joint .430/18.056/3.819 vs C1 .267/16.319/3.299,
C -.236/15.625/2.431. Only 11 joint hits. Secondary diagnostic,
1747 to 2133 comparable names per synthetic history. No causal attribution
to demand, no independent validation or portfolio inference.
