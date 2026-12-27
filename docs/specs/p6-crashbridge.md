# Crash bridge freeze, offline only
Read Claude CRASH_HOLD event purchase times (not signal times). Audit
rounded CRASH_HOLD_LOOK list only, no new post-2023 signal tests.
Own pre-2024 hourly archive: daily top 100 by median of last 30 UTC
days of sum(close*volume), 20 complete days, last two complete, 60d
age. Use existing 659 identities. Claude timestamps rounded UP to hour.
Separately rerun hourly analogue at closes: at least 50 observations,
half with 4h log move <= -.10. Buy next hourly open after one further
hour. 24h cooldown from buy. Not a 15 minute reproduction.
Equal-weight event, .30% round trip, 1% stress. Compare +24h with
+72h, delayed one and two hours (same 24h duration), same names
bought 2,4,7,10,14 days later. Missing endpoints unknown, common
names for each paired comparison. Report coverage, median, worst,
without best two and without 2021. Month bootstrap 80% intervals.
Control 20 hourly common/residual sign histories with log-cosh, fixed
liquidity membership, detect anew. Require comparable counts and
>=16 wins on 24h vs later, positive 80% lower limit on both net and
excess and positive stress and exclusions. No portfolio inference.
For existing P6+A, joint and C mass groups compare 0-24h, 24-168h
after Claude buy vs outside on pre-2024 common window. Cluster on
crash. Require >=10 distinct crashes per stratum to interpret.
No selection by outcome, no changes to live alerts.

## Reproduction
Run files/audit_p6_crashbridge.py with Claude docs/audit/results folder
as positional argument. Requires CRASH_HOLD{,_LOOK}.json and prior probe
cache. Local CSVs under probe/crashbridge. Log threshold corresponds to
9.516% arithmetic loss. Claude scans every 15m, takes grid i+2, gap
>=97 bars. Hourly analogue takes i+2 and gap >=25 hours. Unlike Claude
we subtract fixed .003 from gross returns, use approximated turnover and
our prior universe, without further asset filters. Requiring prior two
complete days excludes 2020-12-01 (zero eligible). Match all endpoints
on >=50 members. Future completeness can bias results. Supplemental
24h-only and missing-at-zero stress, median and six-hour matching are
post hoc. Claude windows 2018-03..2022-12 and 2023-03..2023-12.
Skip Jan/Feb 2023 and first week March for phase comparison. Latest
crash resets age. Average within crash then across crashes. Outside
means by timestamp, no matched causal interpretation.
All 659 local identities checked; 405 with pre-2024 hours, Aug 2017
to Dec 2023. Training history already inspected. No new holdout.

## Results
Claude rounded 2024-25 list mean basket 6.45%, 9/14 positive. Excluding
2025-10-10 basket and third both 3.70%. Not a fresh test.
Pre-2024 Claude purchase times 54/55 paired, 5260/5270 member-events,
38/54 positive, mean 3.2005%, month resample 80% [1.951,4.437], median
3.633%, worst -25.485%. +1/+2 hour extra delay 2.923/2.423%. 72h 3.351%.
Later controls 0.351%, excess 2.849 pp [1.646,3.926]. Without top two
2.485%, excluding 2021 .889%, 1% cost 2.501%. 24h-only 3.189%, missing
as zero recovery 3.147%. 2021 accounts for 29/54.
Hourly 34 detected, 33/55 Claude times within 6h. 33 paired, 3216/3222,
22/33 positive, 3.645% [2.355,5.008], excess 2.919 pp [1.715,4.225].
Without top two 2.241%, excluding 2021 2.620%. 24h-only 34 at 3.895%.
Rejected: beats 12/20 synchronized hourly excesses, 15/20 on median,
21-32 paired null events vs 33. Synthetic extremes are large and the
liquidity list is fixed. No 15m null claim.
Only 3 crash clusters in first day, unknown. Days 2-7 include 55 batches
across 14 crashes. P6A/joint/C mean -1.382/-2.937/-3.812%, early
13.87/11.08/12.08%, cycles 3.87/2.83/1.73%. Outside C +.666% (264),
18.42% (247), 2.03% (246). Exploratory, no gate or Telegram activation.
