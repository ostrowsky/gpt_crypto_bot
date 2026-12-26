# Five market gates, 2026-12-26
Freeze before evaluation. Original and all five p6-b-null hourly archives
with identical ABCDE candidate and exit semantics, 659 assets, no capital
allocation, annual predictions from 2019 through Dec 25 2026. Local
outcomes only. Previous full UTC day required. Daily spot flow and BTC
derivative records are shuffled by complete day within calendar year
on controls, with the market block using common permutation and spot
independent by asset. Missing records remain missing. Synthetic external
features are decoupled from shuffled price; no claim of realistic null.
All day gates use only prior observations. UTC first two in chronological
order, simultaneous P6A first then symbol. No ex-post ranking. Compare
to ungated first two and random thinning matched by day (ex post control).
1. Two consecutive days of net aggressive buying, latest buy turnover
above prior seven-day median.
2. BTCUSDT perpetual daily open interest increase, last funding <=
0.03%. Where BTCUSD perpetual snapshots exist require forced buy
quantity <= forced sell quantity. Also evaluate matched dates with
and without liquidation gate. Report limited availability explicitly.
3. Breadth increased on two successive days, latest increase >=5pp.
4. Positive asset when median asset declined, 3-day excess positive.
5. Ridge regression of next day equal-weight mean clipped spot return
(+-30%) on market features; previous UTC years fit, minimum 180 days,
admit when forecast >0.3%. All breadth/market dates require 20 assets.
Joint majority >=3 of 5, require coverage of all five (liquidation
condition conditional). No imputation of votes. Same 15bp per side,
first third, peak +/-24h and 80% retained. Count each leg once per
entry period. Report unknown separately. Require positive mean net and
higher unique cycle density than same-day random, beat >=4/5 shuffles
on both mean and density uplift, overall and in both 2024-25 and 2026.
TH-01..12. No live changes. Periods reused, exploratory only.

## Reproduction and verdict
Run p6_daily_sources.py then audit_p6_market_five.py after p6-b-null.
Files under continuation659/cascade/five/null/daily are local artifacts.
All 659 symbols included, BCCUSDT had no 2019+ candidates. BTC USD-M
OI daily first/last observations require 00 and 23 UTC hours. BTC
COIN-M liquidation snapshots cover 472 days (Jun 25 2023-Oct 14 2024);
no inference for other dates. Daily market return uses contiguous
UTC open to close clipped per coin before aggregation. Forecast inputs:
mean, median, dispersion, positive fraction, breadth change, seven-day
mean and std of mean return and seven-day average breadth. Ridge 100.
3-day relative strength sums clipped daily excess over cross-section median.

All rejected. Alerts / cycles / closed / net mean percent:
flow 3774 / 24 / 3751 / -1.083, derivatives 1742 / 22 / 1724 / -1.521,
breadth 523 / 15 / 517 / +0.185, strength 2079 / 12 / 2067 / -1.386,
forecast 764 / 2 / 756 / -1.528, joint 1321 / 4 / 1316 / -1.393.
Breadth exceeds 3/5 shuffled cycle lifts and 5/5 means. Removing best
trade post hoc yields -0.342% on 516. Recent period means negative.
Controls break synchrony, so daily candidate counts can differ sharply.
