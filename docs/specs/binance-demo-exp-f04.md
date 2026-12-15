# EXP-F04 · 2026-12-15 · frozen before leg inspection

Diagnostic extension of [F01](binance-demo-exp-f01.md), commit 995caba.
All pair returns seen, including negative net means on 4/12/24/48 h,
positive price component and known incomplete histories. No independent
holdout, new model, selection, live trading or promotion. Question: which
side contributes price, funding and net on the original Query pairs?

F04-A. Full 2020-01-01 through 2026-10-21 UTC. Verify F01 SHA256 source,
manifest, picks, daily and ticket ledgers and used market hashes. Read
both source projects without writing to F01 or Claude. Replay each Query
pair unchanged, including unknowns. Tick is Unix 15 minutes. Entry t+1,
exit t+1+4h ticks for horizon h hours. Each side USD 10000/h at entry,
fixed units. Apply F01 path, payment [entry,exit), daily marks, 10/20 bp
per fill. Price at midnight belongs to preceding interval, fills and
funding to their UTC day. Unknown either side censors both, including
empty input grid as F01. Require original ticket and daily reconstruction
to 1e-7 USDT, matching identities, dates, risk and capacity flags. Stop
on mismatch. No doubling when a leg is examined in isolation.

F04-B. Independently verify eligibility at decision per selected leg:
four contiguous preceding low × base-volume proxies ≥25k each and ≥250k
total, funding strictly earlier within 32 ticks. Abort on violation.
Log entry and exit participation separately (fill notional / low × volume)
and adverse 90% excursion warning. Never exclude on realised liquidity.
Record aggregate same-contract simultaneous fills at the same tick, gross
before netting, as supplementary capacity warning. Missing ticket fills
make this a lower bound. No exchange depth, liquidation or solvency claim.

F04-C. Primary attribution uses exactly F01 common Query and growth complete
14-day blocks anchored on Jan 1 2020, including cash. Price, signed funding,
positive costs, net and stress by side; report annual and phase splits,
28/56-day sensitivity, positive days, drawdown within contiguous complete
segments. Secondary comparator: same-direction same-size BTCUSDT perpetual
at identical timestamps and costs if BTC eligible and path known, otherwise
censor affected days on separate common blocks. Benchmark is not beta-neutral.
Joint resample within each common sample, seed 27011, 19999 draws as F01.
For each side × horizon require positive net, stress, excess vs BTC and
excess vs same side of growth rule (on primary blocks). Maximum centered
one-sided p then Holm across eight; 95% percentile intervals descriptive.
Under 30 primary or BTC blocks set p=1 and INCONCLUSIVE. Only flag for
future study if adjusted p<.05 and all lower bounds positive at 28 and
56 days with ≥30 blocks. No claim of profitability. Preserve unknowns,
input/output digests, tickets, daily rows and audit evidence locally.
