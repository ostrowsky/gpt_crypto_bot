# C+M causal diagnostics
Frozen before computation. Offline pre-2024 p6-cdemand inputs, exits,
F/C1/C+M, 20 shared sign histories and one equal vote per simultaneous
group. Synthetic side flips as before. Keep historical basis, funding,
OI and volumes fixed, not an exchangeable null. Exact symbol only.
1 Drop one of spot/perp/price/OI votes at a time, fixed coverage.
2 Leading demand: positive spot and perp imbalance in prior day with
nonpositive prior return. Score extra vote, no future price condition.
3 Absorption proxy: spot sellers dominate but current daily return >=0.
4 Heat penalty: both last known funding (strictly earlier, <=12h)
and last closed perp premium over spot positive. Show each alone.
Add binary votes to original count before ranking; joint keeps four
votes plus lead, absorption and negative heat. Missing extra inputs
freeze affected C1 mass. Repeat on groups restricted to two best C names
with complete inputs (sid tie boundary). Also show matched M.
5 Confirmation on M after 4/8/12h, joint after 8h. Accept only if
closed price above alert entry and original exit not yet triggered.
Enter at delayed open, keep original live exit, relabel swings from
actual entry. Rejected slots zero per alert; report conditional returns,
pre-entry drift, and unconditional delayed controls on same names.
Use paired contrasts to M, F and C1 and uniform, shared month sign maxT,
80% month intervals, exclude best year and five best events, compare
net and cycle lifts against >=16/20 controls. Require positive net,
higher net and cycle rates vs M and uniform, preservation of >=30%
early swings, robust positive lifts, adjusted p<=.05. No tuning.

## Reproduction and verdict
Run pyembed/python.exe files/audit_p6_cmlead.py after p6-cdemand and
p6-external archives. Universe 659, 405 observed pre-2024, 9372029 hours
from Aug 2017, 381 groups/9161 names. 3553 complete vs 1794-2182 synthetic.
Frozen controls reproduced all seeds. Complete net/early/hit 354/336/334.
Percent net per original alert/early/hit: F 1.420/18.173/2.456,
C1 1.591/19.494/2.695, M 1.918/19.643/2.844, uniform .771/17.232/2.818.
Net without price/spot/perp/OI 1.918/1.733/1.863/1.678.
Lead 1.789, absorption 1.733, heat 1.694, mix 1.536. Confirmation
4/8/12h .853/1.461/1.212, conditional trades 2.041/3.326/2.864.
Joint 1.179/11.826/1.796, conditional 2.755/27.336/4.152.
8h 1.461/11.976/2.096 vs M net lift -.457 pp (80% -1.296 to .348),
4/20 null wins, -.769 excluding top five. Joint 3/20. Minimum primary
adjusted p .6279, all rejected. Null mean M .075 and 8h .043.
Post hoc timing diagnostic: among accepted 8h trade equivalents 155.5,
pre-entry drift 2.081%, net 3.326%, skipped still open .653%.
Equal monthly count control lift 1.538 pp, 20/20, separate four-way
maxT .1008. Joint 1.488 pp, 20/20, .0736. Not confirmatory.
Matched pairs 309 groups: M .332 net, 8h .669 per alert and 1.441
per trade. Synthetic sign changes preserve calendar but not event mix.
No deployment or portfolio claim.
