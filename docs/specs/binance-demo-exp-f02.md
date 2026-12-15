# EXP-F02 · 2026-12-15 · preregistered historical diagnostic

Follow [F04](binance-demo-exp-f04.md) and [F01](binance-demo-exp-f01.md).
Disclosed before split: all-known F04 short means −6.84/−7.50/−2.75/−0.78
USDT/day. 4h complete-block mean +2.83; prior schedule and tail effects.
No independent history. No signal bot or SIG-01 input, network, orders,
worker change, refit or promotion. One fixed test, no threshold sweep.

A. Verify F04 hashes and all used cache files. All Query shorts already
matched at decision, 2020-01-01 to 2026-10-21 UTC, h=4,12,24,48. No
replacement. Reconcile identities and known F04 short outcomes to 1e-7.
Buy protection via long is removed. Evaluate unfiltered and keep only if
latest settled rate strictly before decision (age ≤8h) >0. Same tick
excluded, no prediction of next payment. Each retained position enters
at t+1 15m open, stays 4h ticks, fixed 10000/h USDT. Recheck four prior
15m low × volume ≥25k each and ≥250k in total. Report per-leg and gross
combined participation >1% by symbol and fill time. Never drop on future
liquidity. Preserve actual observed funding proxy [entry,exit), fixed units,
entry/exit costs 10 bp each, 20 stress. Report price and funding separately.

B. Primary fixed-ticket diagnostic uses F04 midnight convention on every
known short day including zero decisions. Retain valid shorts even if
long unavailable. Empty panel or missing short path masks affected days,
no complete-block deletion. Publish own coverage and common-mask results.
CASH=0. Random skip control = expected PnL for uniform subsets keeping
exactly same number of decisions per calendar year and UTC phase, selected
before looking at outcomes. Ex post benchmark only. Report comparison
to original, year and phase, excluded group, missingness, tail contribution.
Joint daily net, stress, net minus original, net minus random, same calendar
including NaN masks. Circular 14d bootstrap (28/56 sensitivity), seed 27011,
19999 draws, trim to actual length, centered one-sided p +1, descriptive
95% percentile intervals. Maximum of four p then Holm across horizons,
require ≥30 disjoint fully observed 14d blocks for information only.
If Holm <.05, positive lower limits on all contrasts at all lengths,
no missing days, margin/capacity flags and positive capital stress, only
qualify for future study. Otherwise NOT_SHOWN or INCONCLUSIVE if too few.

C. Separate finite account simulation, 10k USDT cash, one isolated reserve
of full notional per entry, no compounding or reuse until scheduled exit.
Settle before new fills. Skip insufficient free cash. Flag margin exhaustion
when adverse bar high on short plus accumulated funding and costs leaves
≤1% original reserve (include exit open check). Book full reserve loss
in that scenario. Also stress with a 100% upward intrabar price shock on
each accepted position separately, count failures. Stop accountable replay
on first missing admitted path or unavailable signal. Independent downside
scenario assumes full reserve loss on each missing admitted path, no trade
for absent signals. Scenario only, no mark-price ladder, queue, exact
liquidation, missing settlements inside 8h or exchange filters certified.
Report all gaps. Preserve ledgers, checksums and review bundle in runtime.
