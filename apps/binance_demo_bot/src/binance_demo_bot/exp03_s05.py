"""Offline EXP-03.5. Run from repo root with src/binance_demo_bot on sys.path."""
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import exp03_s03 as s
import exp03_s04 as prior
from exp03_s02 import fixed

DEST = s.DEST/"s05"
TIMING = s.ROOT/"exp02/timing"
HIST = s.ROOT/"exp01-economic"
N = 50000


def controls(symbols, names, liquid, y):
    pool = liquid & (symbols[:, None] != np.asarray(names))
    n = pool.sum(1)
    total = np.where(pool, y, 0.).sum(1)
    return pool, np.divide(total, n, out=np.full(len(y), np.nan), where=n > 0)


def ratio(num, den):
    return np.divide(num, den, out=np.full(len(num), -np.inf), where=den > 0)


def sample(z, counts, run, stage, draws=N):
    rng = np.random.default_rng([27011, len(z), run, stage])
    i = rng.integers(len(z)-run+1, size=(draws, (12+run-1)//run, 1))
    ids = (i+np.arange(run)).reshape(draws, -1)[:, :12]
    return ratio(z[ids].sum(1), counts[ids].sum(1))


def power(sums, counts, run):
    z = sums-counts*(sums.sum()/counts.sum())
    cal = sample(z, counts, run, 0)
    ev = sample(z, counts, run, 1)
    critical = np.sort(cal)[int(.95*N)-1]
    size, p = [(ev+d > critical).mean() for d in (0, 10)]
    mde = np.nextafter(critical-np.sort(ev)[N//5], np.inf)
    return dict(blocks=len(z), run=run, critical=critical, size=size, power=p,
                size_mc_se=np.sqrt(size*(1-size)/N), power_mc_se=np.sqrt(p*(1-p)/N),
                mde=mde, no_tickets=int((~np.isfinite(ev)).sum()))


def feasible(rows, coverage, causal):
    return bool(causal and coverage >= .99 and rows and
                all(x["mde"] <= 10 and .04 <= x["size"] <= .06 for x in rows))


def decompose(a, b):
    # Maps to (signals, passing signals). New/lost names have no counterfactual rate.
    n, m = sum(x[0] for x in a.values()), sum(x[0] for x in b.values())
    within = mix = 0.
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        p, q = x[0]/n, y[0]/m
        u, v = x[1]/x[0], y[1]/y[0]
        within += (p+q)*(v-u)/2
        mix += (q-p)*(v+u)/2
    return dict(within=within, mix=mix, new=sum(b[k][1] for k in b.keys()-a.keys())/m,
                lost=-sum(a[k][1] for k in a.keys()-b.keys())/n)


def summarize(year, md, symbols, liq, old, trained):
    annual = {}
    for y in np.unique(year):
        m = year == y
        annual[str(y)] = dict(total=int(m.sum()), pick=int(liq[m].sum()),
                              control=int(old[m].sum()), joint=int((old & liq & m).sum()),
                              trained=int(trained[m].sum()), trained_pick=int((trained & liq & m).sum()))
    last = int(md[year == 2026].max())
    groups = []
    for y in (2021, 2026):
        mask = (year == y) & (md <= last)
        a, b = Counter(symbols[mask]), Counter(symbols[mask & liq])
        groups.append({k: (v, b[k]) for k, v in sorted(a.items())})
    return dict(years=annual, through_mmdd=last, components=decompose(*groups),
                counts_2021_2026=groups)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, stamp):
    if digest(path) != stamp:
        raise ValueError(path)
    return path


def audit(t, picks):
    manifest = checked(TIMING/"sha256.txt",
                       "4d9813aa1532e70b353e98b6541c88601715f9bad6040634a905c9d5a99d4311")
    hashes = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()}
    def load(name):
        return np.load(checked(TIMING/name, hashes[name]))
    names = json.loads(checked(HIST/"h04-results/symbols.json",
                       "0f260e4abf84b9061d7311201ecaf1e7b0d5f709398a55ef8e41451d41d380a8").read_text())
    pool = np.load(checked(HIST/"early/robust/pool.npy",
                   "d68823555eee61e25123a32aba821d5915c3e669b3b863090a04c08982aff3f9"))
    p, j = t % 36//6, t//36
    with load("panel.npz") as f:
        ids, peers, x = [f[key][p, j] for key in ("ids", "peers", "x")]
    np.testing.assert_equal(np.asarray(names)[ids], picks)
    scores = load("scores.npy")[p, j]
    if np.any(ids < 0) or np.any(peers < 0) or not (scores > .0035).all():
        raise ValueError("invalid panel")
    fits = []
    for block in range(0, 185, 10):
        cutoff = s.START+block*4032
        times = pool[pool[:, 0] < cutoff, 0]
        # stored timestamp is the last bar's OPEN; its close is one tick later
        lag = int(cutoff-times.max()-1) if len(times) else None
        mask = (t//4032//10 == block//10)
        if ((scores[mask] == 1) != (len(times) < 200)).any():
            raise ValueError("training sentinel mismatch")
        fits.append([block, len(times), lag])
    btc = load("btc.npy")
    ticks = (btc[:, 0]//300000).astype(int)
    close = np.full(ticks.max()-ticks.min()+1, np.nan)
    close[ticks-ticks.min()] = btc[:, 1]
    elapsed = s.START+t
    h = elapsed-ticks.min()
    if min(h) < 289:
        raise ValueError("negative BTC index")
    w = close[h[:, None]+np.arange(-289, 0, 12)]
    expected = x.copy()
    expected[:, 0] = w[:, -1]/w[:, 0]-1
    expected[:, 1] = np.std(np.diff(np.log(w)), axis=1)
    expected[:, 6:8] = close[h-1, None]/close[h[:, None]-[4, 13]]-1
    expected[:, 8] = elapsed % 288/288
    for sid in np.union1d(ids, peers):
        with load(f"s{sid}.npz") as f:
            u, values = f["u"], f["x"]
            for col, symbols in ((2, ids), (4, peers)):
                loc = np.flatnonzero(symbols == sid)
                key = t[loc]//6+1440
                ix = np.searchsorted(u, key)
                np.testing.assert_equal(u[ix], key)
                expected[loc, col:col+2] = values[ix]
    np.testing.assert_allclose(expected, x, atol=1e-12, rtol=1e-10)
    return scores, dict(refit_block_labels_lag_ticks=fits, checked_events=len(t),
                        missing_feature_cells=int(np.isnan(x).sum()), delivery="UNKNOWN",
                        manifest=digest(manifest), timing_symbols=len(np.union1d(ids, peers)))


def dump(name, fields, rows):
    with (DEST/name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields.split())
        writer.writerows(rows)


def economics(t, take, pick, benchmark, btc):
    phase = t % 36//6
    block = t//4032
    observed = take & np.isfinite(pick)
    paired = observed & np.isfinite(benchmark)
    diff = (pick-benchmark)*10000
    count = np.bincount(block[paired], minlength=185)
    sums = np.bincount(block[paired], weights=diff[paired], minlength=185)
    scenarios = [power(sums[-n:], count[-n:], k) for n in (185, 52) for k in (4, 1, 8)]
    expected = sums.sum()/count.sum()
    z = (sums-count*expected)[:184].reshape(-1, 4).sum(1)
    sd = z.std(ddof=1)/count[:184].reshape(-1, 4).sum(1).mean()
    required = int(np.ceil(((1.644854+.841621)*sd/10)**2))
    scheduled = np.bincount(block[take], minlength=185)
    known = np.bincount(block[observed], minlength=185)
    clean = scheduled == count
    complete = scheduled == known
    dump("blocks.csv", "block scheduled observed paired sum_delta_bp",
         zip(range(185), scheduled, known, count, sums))
    rows = []
    for i in range(185):
        for p in range(6):
            mask = take & (phase == p) & (block == i)
            for cost in (22, 35, 44):
                rows.append([i, p, cost, int(mask.sum()),
                             fixed(pick[mask], cost) if complete[i] else np.nan,
                             fixed(pick[mask], cost) if clean[i] else np.nan,
                             fixed(benchmark[mask], cost) if clean[i] else np.nan])
    dump("cash.csv", "block phase cost_bp scheduled pick_net paired_pick_net control_net", rows)
    net = np.array(rows)[:, 4:].reshape(185, 6, 3, 3)
    keep = paired & np.isfinite(btc)
    design = np.column_stack([np.ones(keep.sum()), benchmark[keep], btc[keep]])
    coef, _, rank, _ = np.linalg.lstsq(design, diff[keep], rcond=None)
    gross = 10000*pick[observed].mean()
    coverage = float(paired.sum()/take.sum())
    missing = int(take.sum()-paired.sum())
    return dict(planning=scenarios, independent_56d_clusters=required, influence_sd_bp=sd,
                scheduled=int(take.sum()), observed=int(observed.sum()), paired=int(paired.sum()),
                empty_pool_or_missing_benchmark=int((take & ~np.isfinite(benchmark)).sum()),
                coverage=coverage, active=int((scheduled > 0).sum()), paired_active=int((count > 0).sum()),
                paired_complete=int(clean.sum()), pick_complete=int(complete.sum()),
                paired_complete_active=int((clean & (count > 0)).sum()),
                delta_bp=expected, complete_delta_bp=sums[clean].sum()/count[clean].sum(),
                missing_mean_to_zero_bp=-sums.sum()/missing if missing else None,
                absolute_gross_bp=gross, absolute_net_bp=(gross-np.array([22,35,44])).tolist(),
                paired_pick_bp=1e4*pick[paired].mean(), paired_control_bp=1e4*benchmark[paired].mean(),
                adjusted_intercept_bp=coef[0] if rank == 3 else None, regression_n=int(keep.sum()),
                cash_14d=np.nanmean(net, axis=(0, 1)).tolist(), gross_hurdle=bool(gross >= 54),
                feasibility=feasible(scenarios, coverage, False))


def main():
    DEST.mkdir(exist_ok=True)
    ticks, picks, old = zip(*s.events())
    t, symbols = np.array(ticks), np.array(picks)
    with prior.source() as f:
        np.testing.assert_equal(t, f["t"])
        data = f["data"]
    score, clocks = audit(t, symbols)
    trained = score != 1
    activity = data[:, :, 0].astype(bool)
    y = data[:, :, 2]  # [liquidity, 1h, 3h, ...]
    take = s.selection(t, trained & activity[:, 0], 3)
    pool, benchmark = controls(symbols, s.BASKET[:5], activity[:, 2:7], y[:, 2:7])
    result = economics(t, take, y[:, 0], benchmark, y[:, 7])
    dates = [datetime.fromtimestamp(int((s.START+u)*300), timezone.utc) for u in t]
    year = np.array([d.year for d in dates])
    md = np.array([d.month*100+d.day for d in dates])
    activity_report = summarize(year, md, symbols, activity[:, 0], activity[:, 1], trained)
    dump("events.csv", "tick decision_utc pick old_control trained pick_liq old_liq scheduled pool "
         "pick_r benchmark_r btc_r ETH BNB XRP LTC ADA",
         ([u, d.isoformat(), sym, old[i], int(trained[i]), int(activity[i, 0]), int(activity[i, 1]),
           int(take[i]), "|".join(np.array(s.BASKET[:5])[pool[i]]), y[i, 0], benchmark[i],
           y[i, 7], *y[i, 2:7]] for i, (u, d, sym) in enumerate(zip(t, dates, symbols))))
    result["scheduled_empty_pool"] = int((take & ~pool.any(1)).sum())
    result["pool_sizes"] = dict(sorted(Counter(map(int, pool[take].sum(1))).items()))
    paths = [Path(__file__), Path(s.__file__), Path(prior.__file__),
             Path(__file__).with_name("exp03_s02.py"), DEST/"blocks.csv",
             DEST/"events.csv", DEST/"cash.csv"]
    result.update(kind="HISTORICAL_DESIGN_ONLY", promotion=False, input=[prior.SOURCE, s.SHA],
                  liquidity=activity_report, clocks=clocks, python=platform.python_version(),
                  numpy=np.__version__, hashes={p.name: digest(p) for p in paths})
    (DEST/"report.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("liquidity", "hashes", "clocks")}))
    print(activity_report["years"], activity_report["components"])


if __name__ == "__main__":
    main()
