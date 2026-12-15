# P0 · 2026-12-15 · corrections after EXP-F02 review

Historical diagnostic only. F02-R approximate results and ZIL gap already
seen. Query shorts remain NOT_SHOWN. No new search, no holdout, no orders,
no signal changes or writes to prior experiments. Roll back by ignoring P0.
Independent TH-11 replay follows production-capacity-catboost.md on the
established 30-day window with a new output and unchanged policy.

1. Verify frozen F01/F04 Query and Growth pair identities and masks plus F02
   short tickets, source manifests and used market hashes. Audit all four
   horizons on the original full 2020–Oct 2026 cohort, no re-selection.
   Overlay only Binance ZILUSDT 15m daily Apr 1–2 2022, pinned official
   SHA256, exact grid and sane OHLCV. Reject overlaps and off-grid times.
2. Apply one path gate to both legs. Require exact candles and payment
   timestamps, prior and following funding brackets per F01 and positive
   turnover at entry and exit. Separate terminal inactivity, temporary zero
   volume, gaps and funding uncertainty. Terminal inactivity is no proof of
   delisting. No official settlement without verified contract, price,
   timestamp and payment history. No matching to the next available price.
   Record unresolved legs individually. Never treat censored pairs as cash.
3. Strict F02 finite account stops on absent panel or admitted unknown.
   Disclose a separate sensitivity ignoring absent decisions, using first
   inactive open after last trade for terminal cases and exact zero-volume
   open for temporary cases, observed funding only until proxy close,
   no invented payments. Keep scheduled reserve release. Missing proxy
   stops that scenario. Apply F02 1% margin guard and 10/20 bp per side,
   10000 USDT cash benchmark, count skips. Also show full-loss scenario.
   No approval, no claims about executable delisting prices. Runtime only.
4. Audit Claude BTC/ETH carry read-only, separately check time coverage,
   both legs, signs, costs, basis, capital and marks, benchmark and risks.
   Do not inspect blinded SIG-01 outcomes or restart any service.
