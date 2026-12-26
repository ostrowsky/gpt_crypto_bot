# P6+A pre-2024 audit
Freeze before results. All 659 identities, restrict raw spot bars to
before 2024-01-01 UTC before any shuffling or calculation. Split gaps,
recompute signals and truth. Original plus five p6-b-null permutations.
Full available history for fixed rules and 2019-23 common B window
(earlier years train only for B). Censored tails are unknown. Same 15bp
per side, first log third of >=4d, >=8% and >=4 daily sigma leg,
sale +/-24h from peak retaining >=80% and net positive.
1. Compare chronological first two UTC alerts, P6A-priority without B,
protected B and components vs same hour mean, disclose alternatives.
2. P6A alone 0-2 daily. Equal-hour ties alphabetical, no future sorting.
3. Timing = equal-weight market during each P6A holding period vs
equally long windows moved to other times in the entry year (diagnostic).
Selection = net vs other same-hour candidates and vs contemporaneous
market. Random same-day and same-hour candidate controls for cycle counts.
4. Match P6A entries for live GPT exit vs Claude B (4 to 6 ATR after
three rising closes and +2 initial ATR, 85% lock and zone). Compare paired
closed results, daily cap applied before exits. No overlap restrictions
for alert evaluation. Exit logic uses common causal P6 indicators.
5. Both books: two signals/day, 20 slots, one per symbol, 5% of current
equity including costs capped by cash, exit first, mark hourly. Same
available spot universe equal-weight hourly benchmark at matching gross
exposure, no benchmark fees. Mark stale at last observation, disclose
unresolved end holdings. Compare equity, drawdown and exposure.
Pass requires positive mean after costs, positive advantage after removing
best entry year, higher unique cycle density and mean vs >=4/5 shuffles.
Require portfolio above matching basket. No deployment, TH-01..TH-12.

## Verification and limitations
Run files/audit_p6_pre24.py after the hourly archive is available. For
clean builds use an empty pre24 output directory. Runtime files are
under .runtime/continuation659/cascade/five/null/pre24. Signals and
portfolio are distinct. Hour means include self; others excludes self
and requires alternatives. timing7 fixes seven days against equal length
market windows in the entry year. Costs excluded from seven-day price
comparison. Full and B windows are 2017-23 and 2019-23 respectively.
dropBest removes the highest year by mean, which in the full P6A sample
is just six trades in 2017. Also report dropSum excluding largest total
contribution. Control histories disrupt market synchrony. No significance claim.

Primary books.csv is unreliable: 20 stale positions blocked the original
book. Post hoc stress.csv closes at first resumed hour or writes off the
position after 168 missing hours. Rebalances comparison universe daily
after 61 continuous days, matching portfolio exposure hourly, no fees on
benchmark. Open positions marked at cutoff. No executable delisting prices
assumed. Stress is a sensitivity calculation only, not approval evidence.

659 checked, 405 with history, 392 with ABCDE candidates. 9,372,029 hours.
P6A 51 unique cycles on 1,704 alerts, 1,588 closed mean +0.580%, beats
4/5 cycle densities and 5/5 means. Excluding 2023 by contribution,
-0.743% on 1,052. Common 2019-23 P6A mean excluding best year -0.748%.
Paired closed 1,574 GPT +0.578%, Claude +0.525%, cycles 51 vs 43.
Stress equity 1.295 vs 1.375 basket, max drawdown -56.7%.
Reject promotion. Keep P6A as offline comparator only.
