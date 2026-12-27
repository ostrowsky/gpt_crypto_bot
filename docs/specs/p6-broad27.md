# Broad 4h model and operational signal audit
Offline only. No config, watchlist or notification changes. Freeze C+M,
F, C1, confirmation. Separate populations, no pooled headline.

B. 659 frozen identities, OHLCV strictly before 2024. Use p6-sync
contiguous blocks and 5 common plus residual sign histories, fixed
turnover proxy (sum of hourly close times base volume). Closed bars,
Claude trend_core feature definitions, GPT ordinary P6 exit and costs,
next open. Each third feature bar, train annually 2020..23 on sales
strictly before Jan 1 minus 120d. Clip to +/-30 percent then demean by
same time among eligible training outcomes. CatBoost 300 depth 4 .05
seed 42. Score every bar, threshold previous 90 complete UTC days'
135th coin-day maximum, no overlapping same name, no portfolio cap.
Require both raw net excesses vs equal same-time universe and nearest
10 other volatilities positive in >=80% of month block draws, >=3 years,
above >=4 nulls, positive after dropping top 1% by net. Show missing
exits, non-Claude and inactive splits. Only on pass rank groups by score.
Score pre24 only, static membership metadata reserved for diagnostics.

A. Separate operational replay on all available logs. Evaluate V2 material
events and trace separately, deduplicate first per name and closed bar,
exclude startup reconstruction, use first hourly open strictly following
observation, same 24h and 7d holding, net 15bp each side, same-hour
equal basket. Report coverage, actions, regimes, early and complete
cycles on aligned 4h labels. Test alert overlays individually and union
against logged entries (not historical rewrites of portfolio state).
1 Separate unknown accuracy where identifiable, show zero proxy separately.
2 ADX 25 to below 35. 3 First positive hourly recovery above exit after
losing close within 24h. 4 P6 refreshed watches vs standard on all 659.
5 V2 buy_candidate transitions. One name per hour. Common V2 window,
censor unavailable endpoints. Keep all standalone lifetime results.
No deployment or profitability claims.

## Implementation and evidence
Use pyembed/python.exe files/audit_p6_broad27.py with the Claude 93-name
watchlist and local exchangeInfo JSON as arguments. Symbols from frozen
659 manifest. Membership is diagnostic only. Exchange snapshot serverTime
1798405207724: BREAK/HALT is inactive, not proof of permanent delisting.
Run files/audit_live_broad27.py separately using the production log snapshot.
Results under .runtime/continuation659/cascade/five/null/pre24/sync/broad27,
not versioned. The operational branch is the only one using post-2023 candles.
Real and synthetic OHLC use the existing sync sign/logcosh mechanism,
matching wicks and keeping historical volume proxy fixed. Not an exact null.
20,000 resamples of whole calendar months. Selection denominators vary,
unresolved trades, neighbors and unconfirmed final swings remain unknown.

### Branch B (rejected)
9,372,029 hours, 405 identities, 393 with long blocks, 1,497,138 rows per
history before third-bar training subsample. All 1617 selected returns
verified against ordinary() including censoring. 1543 closed on 661 bars.
Net +7.810%, median +1.261%, 149/1460 early, 34/1442 full.
Excess vs market +2.176 pp [.884,3.422], vs ten +1.215 [.040,2.344]
on 1411. Positive shares .9938/.90985. Both positive in all four years.
Null net means +1.326/-2.333/+.082/+2.131/-1.386%, excess -.233/+.021/
+.292/+.651/-.166 pp. Near +.171/-.087/+.093/+.739/-.138. No exact
zero claim. Real wins 5/5. Outside Claude 1216 closed +2.322/+1.172,
inactive 659 closed +2.760/+1.784. Without top 16 by net +.575/-.356,
or -.404 if trimming 15 from 1411 comparable. No group reranking.
Signal research only, overlapping exposures and no common account.

### Branch A
At extraction on Dec 27 logs include 373290 V2 changes and 1369125
trace rows. Bootstrap/absent previous state excluded, first record
per symbol/timeframe/bar. 372938 changes and 1368792 trace decisions
after cleaning, one malformed trace. 11901 buy transitions. End of hourly
archive Dec 25 23:00 UTC. 11546 available 24h returns -.716% and -.137 pp
vs market. 10863 7d returns, -.357 pp relative. Diagnostic first buy to
next sell ignores repeats while open. 7125 pairs, 15 still open, 7011
priced distinct-hour trades, median 8 hours, -.456% and -.141 pp vs
equal same-hour basket. Not actual execution. All P6 closed 24244 -.112%
and 683/23978 cycles; refreshed 43136 -.439% and 1209/42695.
Cached indicators approximate old decisions with present code: LIVE_LIMIT
minus current candle, rolling 24h after warmup, min two T+3 evaluable
signals. No missing-cache promotion. ADX observations cannot restore
later checks or actual portfolio. Overlays use V2-observed names after
first appearance; refresh replaces prior P6. Deduplicate identical symbol
and 4h entries for common exit and labels, hourly entries for 24h/7d.

### Overlay results
Rebuilt 2132/2282 distinct zero-accuracy name/timeframe bars, 1799
with fewer than two evaluable examples. Per original combined flow:
variant, distinct hourly entries, net 24h %, 24h vs market pp,
early %, complete cycles (distinct four-hour entries with resolved labels).
Baseline 11973 -.403 -.131 9.521 274/9947
Unknown 13219 -.394 -.117 9.651 292/10610
ADX 17273 -.331 -.070 9.895 367/12794
Recovery 16898 -.378 -.075 9.276 352/12872
Refresh 12522 -.420 -.128 9.597 290/10377
V2 21654 -.528 -.125 8.567 378/15505
Joint 31870 -.427 -.063 9.023 533/20607
Reject production change. Full details by timeframe and mode in
live_final.csv. Distinct entries may share a swing. 24h and 7d estimates
are comparisons of entry quality, not realized trading or original exits.
A post hoc comparison of logged impulse_speed 15m vs market at 24h
is -.219 pp for bot and +.259 for agent, different periods and mixes.
Review alerts separately, do not infer superiority from that split.
