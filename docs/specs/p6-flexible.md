# P6+A flexible frequency, Dec 26 2026
Offline, no live/Telegram or order changes. Use frozen p6-pre24 candidate
caches, all 659 identities, original plus 5 shuffles. Same confirmed P6+A
entries, GPT exits, 15bp each way, no capital limit. Day is UTC. Preserve
alphabetical tie order for original two baseline and split excess signals
into simultaneous overflow and later hours. Split P6 coincidences and
reactivation-only, also check suppression while already active.
Full fixed samples through Dec 2023. Forecasts annually 2019-23 trained
on earlier known labels with completed exits only. No 2024+ rows.
Freeze before scoring: two CatBoost models, 80 trees depth 4 step .06
seed 75. Predict full cycle and net return (raw); require >=3% estimated
cycle probability and positive estimated net. Do not pass if one-class
training. Features from previous closed hours, source, current time,
concurrent candidate count and count in prior hours today, no later ranks.
Test uncapped, filter all, old two plus accepted extras and those extras
alone. Compare random equal-count same-hour selection in P6A. No credit
for duplicate legs or unresolved tails. Quality means more unique cycles
than old two, no lower cycles per alert or early precision, positive
mean net overall and after omitting best contributing year, exceeding
>=4/5 shuffled means and cycle densities. Diagnose overlap of extra legs.
Repeated history, TH-01..12; no portfolio claim.

Exploratory follow-up after daily size breakdown: group simultaneous
signals into one notification retaining each candidate. Require >=10
confirmed candidates in the current 4h batch or, separately, in the
trailing 24h including current batch. Test each alone and as additions
to the original two. No future day total in the decision. Report mean
of daily means and alerts vs packets. Shuffles break synchrony, so
frequency changes under these controls. Not independent confirmation.

Results on 659 identities (405 with pre-2024 bars). Old two: 51 unique
cycles / 1704 signals. All: 477 / 15570, +1.107% on 14975 closed,
-0.070% excluding 2023 and 0/5 density wins. The two-model gate gives
14 / 1362 and -1.565% on 1265 closes in 2019-23. No primary pass.
Exploratory simultaneousPlus: 350 / 10663, 1777 early / 10061 known,
10293 closes mean +1.2869%, median -3.8243%, omitting 2023 +0.0026%.
Mean of daily means +0.3030%. 1484 batches on 909 days, at most 5
per day, up to 159 names per batch. Mean beats 5/5, density 4/5.
Matched same-hour random count 347.47. Timing and correlated alerts
drive the count; no established within-batch ranking advantage. The
exploratory numerical pass is not a deployment decision. Run
audit_p6_flexible.py after audit_p6_pre24.py. CSVs in pre24/flexible.
