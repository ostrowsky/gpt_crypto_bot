"""Offline only. Frozen rules in docs/specs/p6-hold5.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_quality as q

s = q.s
OUT = q.OUT/"hold5"
NAMES = ["base", "4h", "24h", "A", "B", "C1", "D", "E", "all"]
STREAMS = ["P6A", "joint", "C"]


def recovered(c):
    peak = low = c[0]
    depth = 0.
    for price in c[1:]:
        if price > peak:
            depth = max(depth, 1-low/peak)
            peak = low = price
        else:
            low = min(low, price)
    return depth


def sales(c, m, i, x):
    depth = recovered(c[i-42:i])
    peak = c[i:x].max()
    result = [x, x+1, x+6]+[None]*4+[x, None]
    for j in range(x, min(len(c), x+6)):
        peak = max(peak, c[j-1])
        a = c[j-3:j].min() > c[j-6:j-3].min()
        b = np.log(c[j-1]/c[j-7]) > m[j]-m[j-6]
        up = c[j-1] > c[j-2]
        d = 1-c[j-1]/peak < depth
        flags = (a, b, j == x or up, d, j == x or (up and sum([a, b, d]) >= 2))
        for k, keep in zip((3, 4, 5, 6, 8), flags):
            if result[k] is None and not keep:
                result[k] = j
    return [x+6 if j is None else j for j in result]


def again(c, i, j):
    peak = c[i:j].max()
    for k in range(j, j+6):
        if k >= len(c):
            return None
        if c[k] > peak:
            buy = k+1
            for sale in range(buy+1, buy+7):
                if sale >= len(c):
                    return None
                if sale == buy+6 or c[sale-1] < c[sale-4:sale-1].min():
                    return buy, sale
    return j, j


def grade(o, c, i, j, level, retry):
    if j >= len(o):
        return [np.nan]*4
    factor = o[j]/o[i]*s.b.FEE
    buy = sale = j
    if retry:
        leg = again(c, i, j)
        if leg is None:
            return [np.nan]*4
        buy, sale = leg
        if sale > buy:
            factor *= o[sale]/o[buy]*s.b.FEE
    peak, floor = level
    hit = abs(sale-peak) <= 6 and factor > 1 and min(
        o[sale], factor*o[i]/s.b.FEE) >= floor
    return [factor-1, float(hit), sale-i, float(sale > buy)]


def replay(seed, blocks, original):
    raw = pd.read_csv(s.OUT/f"{seed}.csv")
    data = raw[raw["mode"] == "solo"].reset_index(drop=True)
    sign = np.random.default_rng(seed).choice([-1, 1], s.END)
    market = np.zeros(s.END)
    counts = market.copy()
    paths = []
    for sid, z in blocks:
        bars = s.shuffle(z, original, sign, seed, sid)
        ix = bars[:, 0].astype(int)
        market[ix] += np.log(bars[:, 4]/bars[:, 1])
        counts[ix] += 1
        if len(z) >= 367:
            paths.append((sid, bars))
    market = np.r_[0., np.cumsum(market/np.maximum(counts, 1))]
    groups = {k: list(g.itertuples()) for k, g in data.groupby("sid")}
    result = np.full((len(data), len(NAMES), 4), np.nan)
    corr = np.full(len(data), np.nan)
    for sid, bars in paths:
        t, o, h, l, c = bars.T
        start = int(t[0])
        pool = [r for r in groups.get(sid, ()) if start <= r.t <= t[-1]]
        if not pool:
            continue
        labels = {}
        if any(r.early == 1 for r in pool):
            sd = s.b.live.features(t, h, l, c)[0]
            w = np.flatnonzero(np.isfinite(sd))[0]
            for low, peak, third in s.b.swings(c[w:], sd[w:])[0]:
                bottom, top = c[w+low], c[w+peak]
                for i in range(w+low+1, min(len(c), w+third+2)):
                    if bottom <= o[i] <= bottom*(top/bottom)**(1/3):
                        labels[i] = w+peak+1, bottom+.8*(top-bottom)
        for r in pool:
            i, x = r.t-start, r.sale-start
            past = c[i-18:i]
            corr[r.Index] = np.log(past/np.maximum.accumulate(past)).min()
            if x >= len(o):
                continue
            level = labels[i] if r.early == 1 else (-100, np.inf)
            for k, j in enumerate(sales(c, market[start:], i, x)):
                result[r.Index, k] = grade(o, c, i, j, level, k >= 7)
            if not np.isfinite(r.early):
                result[r.Index, :, 1] = np.nan
    np.testing.assert_allclose(result[:, 0, :2], data[["net", "hit"]], atol=1e-10)
    assert np.isfinite(corr).all()
    rows = []
    for t, g in data.groupby("t"):
        rank = (g.lead.rank()+g.price.rank()).to_numpy()
        extra = pd.Series(corr[g.index]).rank(ascending=False).to_numpy()
        for stream, wt in zip(STREAMS, [np.ones(len(g))/len(g), s.weights(rank),
                                        s.weights(rank+extra)]):
            vals = np.tensordot(wt, result[g.index], axes=1)
            rows.extend((t, stream, name, *v) for name, v in zip(NAMES, vals))
    frame = pd.DataFrame(rows, columns="t stream rule net hit bars retry".split())
    frame["month"] = pd.to_datetime(frame.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    old = pd.read_csv(q.OUT/f"{seed}.csv")
    for stream, name in zip(STREAMS, ["random", "joint", "C"]):
        sub = frame[(frame.stream == stream) & (frame.rule == "base")]
        cols = ["t", "net", "hit"]
        np.testing.assert_allclose(sub[cols], old[old.rule == name][cols], atol=1e-10)
    tmp = OUT/f"{seed}.tmp"
    frame.to_csv(tmp, index=False)
    tmp.replace(OUT/f"{seed}.csv")
    print(seed, len(data), len(frame)//27, flush=True)


def run(first=0, step=1):
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load(min_bars=1)
    for seed in range(first, 21, step):
        replay(seed, blocks, market)



def paired(f, metric):
    x = f.pivot(index=["month", "t"], columns=["stream", "rule"], values=metric)
    assert len(x.columns) == len(STREAMS)*len(NAMES)
    return x.dropna()


def report():
    frames = []
    for seed in range(21):
        f = pd.read_csv(OUT/f"{seed}.csv")
        prior = pd.read_csv(q.OUT/f"{seed}.csv")
        assert set(prior.t) == set(f.t)
        assert f.groupby("t").size().eq(27).all()
        assert set(f.stream) == set(STREAMS) and set(f.rule) == set(NAMES)
        frames.append(f)
    rows, totals, months = [], [], []
    for metric in ["net", "hit"]:
        samples = [paired(f, metric) for f in frames]
        actual = samples[0]
        actual.groupby(actual.index.get_level_values("month")//100).agg(
            ["mean", "count"]).to_csv(OUT/f"annual_{metric}.csv")
        means = pd.DataFrame([v.mean() for v in samples])
        means.to_csv(OUT/f"controls_{metric}.csv")
        for stream in STREAMS:
            a = actual[stream]
            for name in NAMES:
                x = a[name]
                totals.append([stream, metric, name, len(x), x.sum(), x.mean(), x.median()])
                if name in NAMES[:3]:
                    continue
                d = x-a.base
                null = means[stream][name]-means[stream]["base"]
                year = d.index.get_level_values("month")//100
                best = d.groupby(year).sum().idxmax()
                months.append(d.groupby(level="month").sum())
                rows.append([stream, metric, name, d.mean(), (x-a["4h"]).mean(),
                             (x-a["24h"]).mean(), d[year != best].mean(),
                             d.sort_values().iloc[:-5].mean(),
                             int((null.iloc[1:] < d.mean()-1e-12).sum())])
    checks = pd.DataFrame(rows, columns="stream metric rule lift over4 over24 noYear no5 wins".split())
    checks["p"] = q.adjusted(pd.concat(months, axis=1).fillna(0).to_numpy())
    checks.to_csv(OUT/"checks.csv", index=False)
    stats = pd.DataFrame(totals, columns="stream metric rule n total mean median".split())
    stats.to_csv(OUT/"stats.csv", index=False)
    print(stats.pivot(index="rule", columns=["stream", "metric"], values="mean")
          .reindex(NAMES).round(6).to_string())
    print(stats.groupby("metric").n.first())
    print(checks[checks.stream == "C"].round(6).to_string(index=False))
    print("Minimum adjusted p", checks.p.min())
    f = frames[0]
    keep = paired(f, "net").index.get_level_values("t")
    print(f[f.t.isin(keep) & (f.stream == "C")].groupby("rule")[["retry", "bars"]].mean())


if __name__ == "__main__":
    run()
    report()
