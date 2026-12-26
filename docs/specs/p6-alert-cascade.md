# P6 alert cascade, offline
Use the frozen hour bridge universe, data, exits and labels. No capital
constraints. ABCDE candidates include P6A. Score both feeds with one
CatBoost classifier for early entry using closed hours, source and UTC
hour. From 2019 refit annually on earlier resolved labels only. Recompute
the swing boundary at each January cutoff and require exit before cutoff.
2017-18 warm-up. Keep scores above or equal to the training 30th percentile
separately per feed. No live changes. Count non-early resolved alerts as
false, unknown separately. Unique leg key = symbol and start. Count legs
by entry cohort. Compare monthly matched random thinning at equal volume.
Require >=30% fewer false, >=90% of early legs and cycles, no mean net
loss versus unfiltered, and more early legs than random in 2024-25 and
2026 separately. Reused history; diagnostics only, TH-01 to TH-12.

Exploratory follow-up after seeing both filters: retain all P6A alerts,
apply ABCDE threshold only to other alerts. Matched random control also
retains all P6A. Same predictions, no refitting. 659 symbols, 2019 through
Dec 25 2026. Of 242138 non-early alerts the full filter retained 173207
and the protected filter 179824. Of 1382 unique cycles they retained
1227 and 1355. P6A alone retained 962/1206 cycles when filtered.
All rejected: false alert reduction below 30% in 2026. No portfolio
claim. Run audit_p6_alert_cascade.py after the frozen bridge replay.
