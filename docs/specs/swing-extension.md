# Extending the RFO reference account

Registered before replay on 2026-12-16. TH-01 to TH-12, offline only.
Reproduce [swing-objective](swing-objective.md) RFO (regime, risk and
complete-cycle utility), including training fallbacks. Test all 32 subsets
of the following five additions on the same history and one shared account.

## Five independent additions

* S — smooth rises. Add an independent source on the first qualifying
  close. Three consecutive 12h blocks have higher lows, 48h fitted rise
  >=0.6 daily SD, R squared >=0.60, positive 24h gain beating BTC and
  distance from five-day closing low <=2 SD. No volume threshold. This
  source uses its own admission even outside RFO, with original patient
  exits and cooldown. Original accepted orders have priority and win
  duplicate ties. S-only ties use R squared. Test its contribution
  separately because it can also admit symbols filtered out by RFO.
* A — vary F by market. In the bull state require two profitable horizons
  and a 0.15 downside penalty. In sideways require three and 0.40.
  Keep the R and O gates, bearish abstention and the base fee hurdle.
* G — specialize the four-horizon risk regression by contemporaneous
  group. Low volatility means 60-day daily SD <=3%. Of the rest, use
  the ten highest trailing 30-day close-times-volume sums across the
  universe as a liquidity proxy for large names. Third group is the
  remainder. Never assume present market caps were known historically.
  Require >=1,000 mature rows per group, otherwise use pooled F.
* E — estimate extra return from waiting 48h versus immediate sale.
  Train on UTC daily closes using trailing price shape, volatility,
  broad market and BTC features. Target next-open to open 12 bars later,
  in daily SD clipped to +/-3, purging incomplete horizons and gaps.
  Check at every 4h close. Accelerate exit when up >=2 entry SD and
  >=4% and prediction <= -0.10 SD. At the regular exit allow waiting
  up to six bars while forecast >0.10 SD. Never defer an initial 4 ATR
  loss breach. Preserve censoring at boundaries.
* W — allocate at entry. Scale the 10% slot by 4% divided by current
  daily SD (bounded 0.6 to 1.4), then by one plus positive forecast
  margin divided by SD (bonus capped at 30%). Divide by one plus the
  largest positive correlation with current holdings over 84 trailing
  4h log returns. Clamp to 4–16% of equity and available cash. Smooth
  entries without an RFO pass have no forecast bonus. No leverage.

## Evaluation and rollback

Use closed bars through the decision only, next-open fills, 10 slots,
24h between same-symbol starts, 10,000 USDT, 15 bp per side and 30 bp
stress. Same annual CatBoost settings as reference, frozen in January
2024. Full 105-pair archive from 2017-08-17 to 2026-12-16 16 UTC. Chain
BTC blocks to 2023 and report mixed history separately. Run the same 81
continuous pairs for 2024–25, 2026 and 2024 through cutoff uninterrupted.
Use the same >=4-day, >=8%, >=4 SD confirmed swings. Require first-third
entry in time to threshold and log price, profitable same-ticket exit
within 24h of peak and >=80% amplitude retained. Compare with RFO on both
late splits. Require more complete cycles, higher precision, net above
BTC, cash and RFO even in stress, and >=100 resolved entries per window
for a candidate. Reject failures and mark insufficient evidence unknown.

Verify reference parity, timestamps, group membership, independent smooth
starts, delayed and accelerated exits, correlation and capacity. Report
unknowns separately. Prior selection, multiple tests and survivor bias
preclude untouched validation. Stop the research script for rollback.
No production, Telegram or model deployment. Require actual-candidate
replay, future evidence and guarded shadow/canary before adoption.

## Verification on 2026-12-16

Run `pyembed\python.exe -B files\audit_swing_extension.py` against the
frozen swing-objective inputs. All four RFO controls matched their
reference scores, net, stress net and drawdown. Separate reconstruction
of 23,797 continuous fills verified equity, drawdowns and scores using
recorded debits, including bounds for variable sizing. The 81 eligible
pairs had 1,939 confirmed multi-day trends in 2024 through cutoff.

| Arm | Known | Early | Timely | Complete | Net | Stress |
|---|---:|---:|---:|---:|---:|---:|
| RFO | 227 | 35 | 15 | 11 | +41.14% | +31.86% |
| S | 1215 | 164 | 55 | 38 | -70.87% | -79.67% |
| A | 252 | 40 | 16 | 12 | +54.75% | +43.52% |
| G | 271 | 51 | 18 | 12 | +53.40% | +41.38% |
| E | 226 | 38 | 15 | 10 | +35.97% | +27.04% |
| W | 227 | 35 | 15 | 11 | +42.48% | +33.31% |
| AW | 251 | 39 | 16 | 12 | +51.03% | +40.64% |
| SGW | 1221 | 170 | 62 | 42 | -33.59% | -46.60% |
| GE | 269 | 52 | 19 | 9 | +55.50% | +43.45% |
| SAGEW | 1248 | 169 | 47 | 26 | -41.55% | -53.17% |

In all 16 continuous matched comparisons S increased complete count but
reduced net, while E reduced complete count. S bought TRX at 0.2660
on December 8 at 04 UTC. SAGEW exited at 0.2784 on December 14 at 12 UTC.
The swing was unconfirmed at cutoff. AW returned +48.24% over 2024–25
and +5.59% in 2026, with only 2/87 complete in the latter. Of 31 changes,
20 rejected, 11 unknown for insufficient observations. No promotion.
