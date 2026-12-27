"""Offline lifecycle replay. See docs/specs/p6-path14.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_exitprobe as x

s = x.s
OUT = x.OUT/"path14"
N = 84
RULES = ["trend", "flow", "state", "combined"]
LOSS = ["outside", "notEarly", "soon", "late", "price", "full"]


def rolling_fraction(raw, bars, spot):
    total = np.zeros(len(raw))
    buys = total.copy()
    ix = np.searchsorted(spot[:, 0], raw[:, 0]*x.cr.STEP)
    idx = np.flatnonzero(ix < len(spot))
    t, px, q, buy = spot[ix[idx]].T
    valid = ((t == raw[idx, 0]*x.cr.STEP) & np.isclose(px, raw[idx, 4], rtol=1e-5, atol=1e-12)
             & (q > 0) & (buy >= 0) & (buy <= q) & np.isfinite(q))
    j = idx[valid]
    flip = (raw[j, 4] < raw[j, 1]) != (bars[j, 4] < bars[j, 1])
    total[j] = q[valid]
    buys[j] = np.where(flip, q[valid]-buy[valid], buy[valid])
    ans = np.full(len(raw), np.nan)
    win = np.lib.stride_tricks.sliding_window_view
    denom = win(total, 6)
    np.divide(win(buys, 6).sum(1), denom.sum(1), out=ans[5:], where=(denom > 0).all(1))
    return ans


def decisions(c, atr, flow, i, buy, original):
    close = c[i:i+N]
    up = close > c[i-6:i+N-6]
    weak = np.maximum.accumulate(up) & ~up
    share = flow[i:i+N]
    old = flow[i-6:i+N-6]
    missing = ~(np.isfinite(share) & np.isfinite(old))
    fading = np.maximum.accumulate(share > .5) & (share < .5) & (share < old)
    down = (np.r_[buy, close[:-1]]-close)/np.maximum(atr[i-1:i+N-1], 1e-15)
    path = np.r_[0., np.cumsum(down)]
    risk = (path-np.minimum.accumulate(path))[1:] >= 3
    majority = (weak.astype(int)+fading+risk) >= 2
    guard = (np.arange(1, N+1) == original) & (close <= buy)
    # On missing data at the original decision retain the original sale.
    fallback = missing & (np.arange(1, N+1) == original)
    flags = np.stack([weak, fading | fallback, risk, majority]) | guard
    flags[:, -1] = True
    return flags.argmax(1)+1


def labels(bars):
    t, o, h, l, c = bars.T
    sd, atr, _, _ = s.b.live.features(t, h, l, c)
    w = np.flatnonzero(np.isfinite(sd))[0]
    inside = np.zeros(len(c), bool)
    peaks = {}
    for a, k, third in s.b.swings(c[w:], sd[w:])[0]:
        bottom, top = c[w+a], c[w+k]
        inside[w+a+1:w+k+2] = True
        for i in range(w+a+1, min(len(c), w+third+2)):
            if bottom <= o[i] <= bottom*(top/bottom)**(1/3):
                peaks[i] = w+k+1, bottom+.8*(top-bottom)
    return atr, inside, peaks


def prepare(seed, blocks, market, spots):
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    groups = {sid: list(g.itertuples()) for sid, g in d.groupby("sid")}
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    net = np.full((len(d), N), np.nan)
    hit = np.full_like(net, np.nan)
    ages = np.full((len(d), 4), N, int)
    loss = np.full(len(d), -1)
    coverage = np.zeros(len(d))
    for sid, raw in blocks:
        start = int(raw[0, 0])
        pool = [r for r in groups.get(sid, ()) if start <= r.t <= raw[-1, 0]]
        if not pool:
            continue
        bars = s.shuffle(raw, market, signs, seed, sid)
        t, o, h, l, c = bars.T
        atr, inside, peaks = labels(bars)
        flow = rolling_fraction(raw, bars, spots[sid])
        for r in pool:
            j = r.Index
            i, sale = r.t-start, r.sale-start
            peak, floor = peaks.get(i, (-999, np.inf))
            if np.isfinite(r.hit):
                assert bool(r.early) == (i in peaks)
                loss[j] = (5 if r.hit else 0 if not inside[i] else 1 if not r.early
                           else 2 if sale < peak-6 else 3 if sale > peak+6 else 4)
            if i+N >= len(c):
                continue
            prices = o[i+1:i+N+1]
            net[j] = prices/o[i]*s.b.FEE-1
            if np.isfinite(r.early):
                hit[j] = ((np.abs(np.arange(i+1, i+N+1)-peak) <= 6)
                          & (prices >= floor) & (net[j] > 0))
            ages[j] = decisions(c, atr, flow, i, o[i], sale-i)
            coverage[j] = np.isfinite(flow[i-6:i+N]).all()
            if sale-i <= N and np.isfinite(r.net):
                np.testing.assert_allclose(net[j, sale-i-1], r.net, atol=1e-10)
                if np.isfinite(r.hit):
                    assert hit[j, sale-i-1] == r.hit
    tmp = OUT/f"{seed}.tmp.npz"
    np.savez(tmp, net=net, hit=hit, ages=ages, loss=loss, coverage=coverage,
             ids=d[["t", "sid"]].to_numpy())
    tmp.replace(OUT/f"{seed}.npz")
    print(seed, len(d), np.isfinite(net[:, 0]).sum(), flush=True)


def run(first=0, step=1):
    OUT.mkdir(exist_ok=True, parents=True)
    blocks, market = s.load()
    with np.load(x.cr.FLOW/"previous.npz") as p, np.load(x.cr.FLOW/"current.npz") as c:
        spots = {sid: x.cr.archive(sid, [p, c]) for sid in set(i for i, _ in blocks)}
    for seed in range(first, 21, step):
        prepare(seed, blocks, market, spots)



def compare(values, weights, indices):
    """Expected assignment, independent draws for name and sale age."""
    return weights @ values[np.arange(len(indices)), indices], (weights @ values)[indices] @ weights


def evaluate(seed):
    d = pd.read_csv(x.OUT/f"{seed}.csv")
    with np.load(OUT/f"{seed}.npz") as f:
        np.testing.assert_equal(f["ids"], d[["t", "sid"]].to_numpy())
        net, hit, ages, loss, coverage = [f[k] for k in ("net", "hit", "ages", "loss", "coverage")]
    rows, splits = [], []
    caps = np.minimum((d.sale-d.t).to_numpy(), N)-1
    original = d[["net", "hit"]].to_numpy()
    groups = d.groupby("t").indices
    for stream, weights in x.weights(d):
        w = weights.to_numpy()
        for t, ix in groups.items():
            wt = w[ix]
            if np.min(loss[ix]) >= 0:
                counts = np.bincount(loss[ix], weights=wt, minlength=6)
                assert np.isclose(counts.sum(), 1)
                splits.append([seed, stream, t, *counts])
            for k, values in enumerate((net, hit)):
                v = values[ix]
                base = original[ix, k]
                if not np.isfinite(v).all() or not np.isfinite(base).all():
                    continue
                result = dict(seed=seed, stream=stream, t=t, metric=["net", "hit"][k],
                              base=wt @ base, cap=wt @ v[np.arange(len(ix)), caps[ix]],
                              coverage=wt @ coverage[ix])
                for days in (3, 7, 14):
                    result[f"day{days}"] = wt @ v[:, days*6-1]
                    result[f"max{days}"] = wt @ v[:, :days*6].max(1)
                for col, name in enumerate(RULES):
                    idx = ages[ix, col]-1
                    result[name], result[name+"_random"] = compare(v, wt, idx)
                    result[name+"_age"] = wt @ (idx+1)
                rows.append(result)
    f = pd.DataFrame(rows)
    f["month"] = pd.to_datetime(f.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    return f, pd.DataFrame(splits, columns=["seed", "stream", "t"]+LOSS)


def report():
    events, splits = zip(*(evaluate(seed) for seed in range(21)))
    data = pd.concat(events, ignore_index=True)
    data.to_csv(OUT/"events.csv", index=False)
    breakdown = pd.concat(splits).groupby(["seed", "stream"])[LOSS].sum()
    breakdown.to_csv(OUT/"loss.csv")
    print(breakdown.loc[0])
    fractions = breakdown.div(breakdown.sum(axis=1), axis=0)
    fractions.to_csv(OUT/"loss_rates.csv")
    for key, g in data.groupby(["stream", "metric"]):
        bounds = g.groupby("seed")[["max3", "max7", "max14"]].mean()
        assert len(bounds) == 21
        print(key, "nulls below real maxima",
              (bounds.iloc[1:] < bounds.loc[0]).sum().tolist(),
              "null median", bounds.iloc[1:].median().round(6).tolist())
    real = events[0]
    print(real.groupby(["stream", "metric"]).mean().T.round(6).to_string())
    real.groupby([real.month//100, "stream", "metric"]).agg(["mean", "count"]).to_csv(OUT/"annual.csv")
    rows, months = [], []
    for (stream, metric), g in data.groupby(["stream", "metric"]):
        a = g[g.seed == 0]
        for key in RULES:
            diff = a[key]-a.base
            year = a.month//100
            months.append(diff.groupby(a.month).sum())
            null = (g[key]-g.base).groupby(g.seed).mean().loc[1:]
            assert len(null) == 20
            rows.append([stream, metric, key, len(a), a[key].sum(), diff.mean(),
                         (a[key]-a[key+"_random"]).mean(),
                         diff[year != diff.groupby(year).sum().idxmax()].mean(),
                         diff.sort_values().iloc[:-5].mean(), (null < diff.mean()-1e-12).sum()])
    table = pd.DataFrame(rows, columns="stream metric rule n total lift vsAge noYear no5 wins".split())
    table["p"] = x.cr.q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    table.to_csv(OUT/"checks.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
    report()
