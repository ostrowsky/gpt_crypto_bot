"""Offline, frozen test of market inputs. See docs/specs/p6-market.md."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_transfer as ref
from audit_aw_selection import months, path
from audit_p6_transfer import st, t, x
from fetch_p6_market import ASSETS, EX, HOUR, IN, OUT, utc_ms

SEED = 20261220
RULES = ("B", "E", "BE", "F", "G", "FG", "BEFG")
N_TESTS = len(RULES)*4
LATE = ("validation", "test")
METRICS = ("mean", "early_gain", "net_gain")


def book(ts, end_hours, imbalances):
    assert np.all(np.diff(end_hours) == HOUR)
    offsets = (ts[:, None]-end_hours[0])//HOUR-np.arange(1, 5)
    valid = (offsets[:, -1] >= 0) & (offsets[:, 0] < len(imbalances))
    out = np.full(len(ts), np.nan)
    out[valid] = imbalances[offsets[valid]].mean(axis=1)
    return out


def flows(ts, rows):
    day = 24*HOUR
    mapping = {utc_ms(r["time"])//day: r for r in rows}
    assert len(mapping) == len(rows)
    values = np.full(len(ts), np.nan)
    ready = np.zeros(len(ts), bool)
    for i, stamp in enumerate(ts):
        row = mapping.get(stamp//day-3)
        if row and row.get(IN) is not None and row.get(EX) is not None:
            values[i] = float(row[EX])-float(row[IN])
            ready[i] = all(row.get(k+"-status-time") and utc_ms(row[k+"-status-time"]) < stamp
                           for k in (IN, EX))
    return np.where(ready, values, np.nan), values


def series(grid):
    signals = {}
    for name, depth, money in zip(ASSETS, "BE", "FG"):
        with np.load(OUT/f"{name}-depth.npz") as z:
            signals[depth] = book(grid*x.STEP, z["t"], z["imbalance"])
        rows = json.loads((OUT/f"{name}-flows.json").read_bytes())["data"]
        signals[money], signals[money.lower()] = flows(grid*x.STEP, rows)
    result = {}
    for key in (*RULES, "f", "g", "fg", "BEfg"):
        scores = np.stack([signals[k] for k in key])
        result[key] = np.where(np.isfinite(scores).all(0), (scores > 0).all(0), -1)
    return result


def rotations(grid, flag):
    # Same UTC phase and same month, skip holes. One common day offset per month.
    index = months(grid)*6+grid % 6
    out = np.full((31, len(grid)), -1, np.int8)
    for group in np.unique(index):
        ix = np.flatnonzero((index == group) & (flag >= 0))
        if len(ix):
            offsets = (np.arange(len(ix))[None, :]+np.arange(31)[:, None]) % len(ix)
            out[:, ix] = flag[ix[offsets]]
    return out


def statistics(obs, valid, choices):
    # Sum chosen and expected counts in each calendar month for all rotations.
    bucket, month = obs["bucket"], obs["month"]
    counts = np.bincount(bucket[valid], minlength=bucket.max()+1)
    stats = []
    for attr in ("known", "early", "sold", "net"):
        y = obs[attr].astype(float)
        expected = np.bincount(bucket[valid], weights=y[valid], minlength=len(counts))/np.maximum(1, counts)
        for z in (y, expected[bucket]):
            stats.append([np.bincount(month, weights=z*row, minlength=month.max()+1) for row in choices])
    return np.array(stats).transpose(1, 2, 0)


def effects(totals):
    k, kc, e, ec, n, nc, r, rc = totals.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack((r/n, e/k-ec/kc, r/n-rc/nc))


def uncertainty(obs, valid, shifts, days, point_check):
    monthly = statistics(obs, valid, shifts == 1)
    point = effects(monthly[0].sum(0)[None, :])[0]
    np.testing.assert_allclose(point, np.array(point_check, float), atol=1e-10, equal_nan=True)
    rng = np.random.default_rng(SEED)
    n = len(days)
    weights = rng.multinomial(n, np.full(n, 1/n), size=50000)
    draws = effects(weights @ monthly[0])
    offset = rng.integers(0, days, size=(1999, n))
    dummy = effects(monthly[offset, np.arange(n)].sum(1))
    result = {}
    for j, label in enumerate(METRICS):
        values = draws[:, j]
        finite = values[np.isfinite(values)]
        result[label+"_lower"] = (float(np.quantile(finite, .05/(6*N_TESTS)))
                                   if len(finite) >= 49500 else None)
        if j:
            result[label+"_p"] = (float((1+(dummy[:, j] >= point[j]-1e-12).sum())/2000)
                                   if np.isfinite(dummy[:, j]).all() and np.isfinite(point[j]) else None)
    return result


def descriptive(obs, valid, take):
    # Nominal, paired monthly intervals for context only. Never used for decisions.
    monthly = statistics(obs, valid, take[None, :])[0]
    n = len(monthly)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000)
    draws = effects(weights @ monthly)
    return {key+side: value for j, key in enumerate(METRICS)
            for side, value in zip(("_lo95", "_hi95"), x.v.interval(draws[:, j]))}


def positive(row):
    return all(row[k] is not None and row[k] > 0 for k in ("mean", "early_gain", "net_gain"))


def decision(row):
    if row["sold"] < 100 or min(row["sale_months"], row["grade_months"]) < 6:
        return "UNKNOWN"
    if any(row[k] is None for k in ("mean", "early_gain", "net_gain", "non_early_mean", "eligible_bad")):
        return "UNKNOWN"
    if not positive(row) or row["non_early_mean"] < row["eligible_bad"]:
        return "FAIL"
    fields = ("mean_lower", "early_gain_lower", "net_gain_lower")
    p = ("early_gain_p", "net_gain_p")
    if any(row[k] is None for k in (*fields, *p)):
        return "UNKNOWN"
    ok = all(row[k] > 0 for k in fields) and all(row[k] <= .05/N_TESTS for k in p)
    return "PASS" if ok else "FAIL"


def difference(a, b):
    return None if a is None or b is None else a-b



def evaluate(obs, pool, flag, shifts, days, **labels):
    valid = pool & (flag >= 0)
    take = pool & (flag == 1)
    base, _ = x.summarize(obs, valid)
    score, _ = x.summarize(obs, take)
    prob = x.v.inclusion(obs["bucket"], valid, take)
    assert np.isclose(take.sum(), prob.sum())
    random_early = x.v.ratio(prob @ obs["early"], prob @ obs["known"])
    random_net = x.v.ratio(prob @ obs["net"], prob @ obs["sold"])
    stats = dict.fromkeys(("mean_lower", "early_gain_lower", "net_gain_lower", "early_gain_p", "net_gain_p"))
    stats.update(dict.fromkeys(k+s for k in METRICS for s in ("_lo95", "_hi95")))
    early = difference(score["precision"], random_early)
    net = difference(score["mean"], random_net)
    if shifts is not None:
        assert np.array_equal(shifts[0], flag)
        stats.update(uncertainty(obs, valid, shifts, days, [score["mean"], early, net]))
    if labels["segment"] == "all" and score["sold"]:
        stats.update(descriptive(obs, valid, take))
    row = dict(**labels, total=pool.sum(), eligible=valid.sum(), missing=(pool & ~valid).sum(),
               eligible_bad=base["non_early_mean"], eligible_net=base["mean"], eligible_early=base["precision"],
               eligible_unique=base["unique"], eligible_cycles=base["cycles"], **score,
               sale_months=len(np.unique(obs["month"][take & obs["sold"]])),
               grade_months=len(np.unique(obs["month"][take & obs["known"]])),
               control_early=random_early, control_mean=random_net,
               early_gain=early, net_gain=net, **stats)
    row["status"] = decision(row) if shifts is not None else "diagnostic"
    return row


def trend(grid):
    with np.load(st.w.OUT/"bars.npz") as z:
        bars = z["BTCUSDT"]
    prices = {int(b[0]//x.STEP): b[4] for b in bars}
    return np.array([int(prices[i-1] > prices[i-181]) if i-1 in prices and i-181 in prices else -1
                     for i in grid])


def window(d, stream, plan, mask, window_name, grid, market, rotated, regimes, original):
    lo, hi = t.periods()[window_name]
    watch = d["times"][:, 0]
    idx = st.cohort(d, plan, mask & (watch >= lo) & (watch < hi), hi)
    col = plan[idx]
    stamp = d["times"][idx, col]
    pos = stamp-grid[0]
    assert (pos >= 0).all() and np.array_equal(grid[pos], stamp)
    by_watch = np.zeros(len(watch), int)
    month = months(stamp)
    by_watch[idx] = month-month.min()
    obs = x.observe(d, idx, col, hi, by_watch, None)
    unique, counts = np.unique(months(grid), return_counts=True)
    days = (counts // 6)[np.searchsorted(unique, np.arange(month.min(), month.max()+1))]
    pools = {"all": np.ones(len(idx), bool)}
    if window_name == "continuous":
        core = np.isin(d["symbols"][obs["sid"]], original)
        pools.update(core=core, outside=~core, rising=regimes[pos] == 1, other=regimes[pos] == 0)
    for name, pool in pools.items():
        for rule in ("base", *market):
            shifts = None
            if name == "all" and window_name in LATE and rule in RULES:
                shifts = rotated[rule][:, pos]
            flag = np.ones(len(idx), int) if rule == "base" else market[rule][pos]
            yield evaluate(obs, pool, flag, shifts, days, stream=stream, period=window_name,
                           segment=name, rule=rule)


def gate(rows):
    a, b = [next(r["status"] for r in rows if r["period"] == p) for p in LATE]
    if "UNKNOWN" in (a, b):
        return "UNKNOWN"
    if "FAIL" in (a, b):
        return "FAIL"
    splits = [r for r in rows if r["segment"] != "all"]
    assert len(splits) == 4
    if any(not r["known"] or not r["sold"] for r in splits):
        return "UNKNOWN"
    return "PASS" if all(positive(r) for r in splits) else "FAIL"


def verify(rows):
    with (ref.OUT/"matrix.csv").open(encoding="utf-8-sig") as f:
        old = {(r["period"], r["policy"], r["source"], r["rule"]): r for r in csv.DictReader(f)}
    for r in rows:
        if r["rule"] != "base" or r["segment"] != "all":
            continue
        s = r["stream"]
        reference = old[r["period"], "raw" if s in ("P6", "B") else "D",
                        s if s in ("P6", "B") else "union", "QVK" if s == "D_QVK" else "base"]
        for k in ("signals", "early", "known", "unique", "cycles", "sold", "mean"):
            assert np.isclose(r[k], float(reference[k])), (s, r["period"], k)


def main():
    meta = json.loads((ref.OUT/"transfer_inputs.json").read_bytes())
    assert meta["inputs"] == st.read("inputs") and meta["inputs"]["pairs"] == 659
    assert x.a.digest(st.w.OUT/"bars.npz") == meta["inputs"]["bars"]
    d = t.sample()
    assert len(d["symbols"]) == 659
    files = [OUT/f"{asset}-{suffix}" for asset in ASSETS for suffix in ("depth.npz", "flows.json")]
    files += [Path(__file__).with_name(name+".py") for name in
              ("audit_p6_market", "fetch_p6_market", "audit_p6_transfer", "audit_p6_external",
               "audit_p6_tiers", "audit_p6_timing", "audit_p6_stages", "audit_p6_value")]
    inputs = {p.name: x.a.digest(p) for p in files}
    original = path.read("core")["cohort"]
    assert len(original) == 81
    grid = np.arange(utc_ms("2017-08-01")//x.STEP, utc_ms("2026-12-17")//x.STEP)
    market = series(grid)
    rotated = {k: rotations(grid, market[k]) for k in RULES}
    regimes = trend(grid)
    rows = []
    outcomes = {}
    for pol in ("raw", "D"):
        file = ref.OUT/(pol+".npz")
        assert x.a.digest(file) == meta["hashes"][pol]
        with np.load(file) as z:
            plan = z["plan"]
            masks = (dict(P6=d["source"] != 2, B=d["source"] == 2) if pol == "raw" else
                     dict(D=plan >= 0, D_QVK=ref.choose(z, "QVK")[1]))
        for stream, mask in masks.items():
            for period in t.periods():
                rows.extend(window(d, stream, plan, mask, period, grid, market, rotated, regimes, original))
            outcomes[stream] = {k: gate([r for r in rows if r["stream"] == stream and r["rule"] == k])
                                for k in RULES}
            print(stream, outcomes[stream], flush=True)
    assert len(rows) == 4*9*12
    verify(rows)
    assert inputs == {p.name: x.a.digest(p) for p in files}
    with (OUT/"results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = dict(frozen=meta, hashes=inputs, original=original, outcomes=outcomes,
                    seed=SEED, result=x.a.digest(OUT/"results.csv"))
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
