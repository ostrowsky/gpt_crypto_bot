"""Offline only. docs/specs/p6-broad27.md."""
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_sync as s
from audit_p6_crest import origins

OUT = s.OUT/"broad27"
NAMES = s.a.NAMES
BTC = list(NAMES).index("BTCUSDT")
FEE = s.b.FEE


def exits(o, c, sd, atr, start, entries):
    """Vectorized cohorts using the same transitions as p6_trends.exit_due."""
    ids = np.arange(len(entries))
    b = o[entries]
    peak = b.copy()
    floor = b-4*atr[entries-1]
    sigma = sd[entries-1]
    arm = b*np.maximum(1.08, np.exp(4*sigma))
    guard = np.zeros_like(b)
    until = np.zeros_like(entries)
    phase = np.zeros(len(b), int)
    sale = np.full(len(b), len(c))
    prior = pd.Series(c).rolling(6).min().shift(4).to_numpy()
    lag = 0
    while len(ids):
        lag += 1
        ids = ids[entries[ids]+lag < len(c)]
        j = entries[ids]+lag
        p, x = phase[ids], c[j-1]
        lock = b[ids]+.8*(peak[ids]-b[ids])
        stop = ((p == 1) | (p == 2)) & (x <= guard[ids])
        stop |= (p == 1) & ((j >= until[ids]) | (x >= lock))
        resume = (p == 2) & (x >= arm[ids])
        stop |= (p == 2) & ~resume & ((j+start) % 3 == 0) & (x < prior[j])
        phase[ids[resume]] = 3
        sale[ids[stop]] = j[stop]
        live = ids[~stop]
        k = live[(phase[live] == 0) | (phase[live] == 3)]
        j = entries[k]+lag
        x = c[j-1]
        peak[k] = np.maximum(x, peak[k])
        floor[k] = np.maximum(floor[k], peak[k]-4*atr[j-1])
        lock = b[k]+.85*(peak[k]-b[k])
        armed = peak[k] >= arm[k]
        cut = x < np.where(armed, np.maximum(floor[k], lock), floor[k])
        leave = cut & ((x <= b[k]) | (phase[k] == 3) |
                       (armed & ((lock < floor[k]) |
                        ((x-b[k])/np.maximum(peak[k]-b[k], 1e-100) >= .75))))
        sale[k[leave]] = j[leave]
        change = cut & ~leave
        u = k[change]
        phase[u] = np.where(armed[change], 1, 2)
        guard[u] = np.maximum(b[u], x[change]*np.exp(-sigma[u]))
        until[u] = j[change]+18
        ids = live[sale[live] == len(c)]
    return sale


def labels(bars, sd, entries, sale):
    t, o, h, low, c = bars.T
    warm = np.flatnonzero(np.isfinite(sd))[0]
    legs, bound = s.b.swings(c[warm:], sd[warm:])
    early = np.where(entries <= warm+bound+1, 0., np.nan)
    hit = early.copy()
    for a, k, third in legs:
        bottom, peak = c[warm+a], c[warm+k]
        j = np.arange(*np.searchsorted(entries, [warm+a+1, warm+third+2]))
        px = o[entries[j]]
        j = j[(px >= bottom) & (px <= bottom*(peak/bottom)**(1/3))]
        early[j] = 1
        j = j[sale[j] < len(c)]
        hit[j] = ((abs(sale[j]-warm-k-1) <= 6) & (o[sale[j]] >= bottom+.8*(peak-bottom))
                  & (o[sale[j]]*FEE > o[entries[j]]))
    hit[sale >= len(c)] = np.nan
    return early, hit


def own(bars, q, sid):
    t, o, h, l, c = bars.T
    sd, atr = s.b.live.features(t, h, l, c)[:2]
    i = np.flatnonzero(np.isfinite(sd[:-1]))+1
    if not len(i):
        return
    lg = np.log(c)
    low = origins(c, sd, i[0]-1)
    def roll(a, n, method="mean"):
        return getattr(pd.Series(a).rolling(n*6), method)().to_numpy()
    feat = [(lg-lg[low])/sd, np.log1p(np.maximum(0, np.arange(len(c))-low))]
    feat.extend((roll(lg, n, "max")-lg)/sd for n in (20, 60))
    feat.extend((lg-np.roll(lg, n*6))/sd for n in (1, 3, 7, 14, 30))
    feat.extend([sd, atr/c/sd])
    feat.extend(np.log((roll(q, n)+1e-9)/(roll(q, 20)+1e-9)) for n in (1, 3))
    feat.extend(np.log(c/roll(c, n))/sd for n in (7, 25, 99))
    feat.extend([(roll(lg, 5, "max")-roll(lg, 5, "min")) /
                 (roll(lg, 20, "max")-roll(lg, 20, "min")+1e-9),
                 roll(np.r_[0., np.diff(c) > 0], 2)])
    sold = exits(o, c, sd, atr, int(t[0]), i)
    net = np.where(sold < len(c), o[np.minimum(sold, len(c)-1)]/o[i]*FEE-1, np.nan)
    early, hit = labels(bars, sd, i, sold)
    return np.column_stack([t[i], np.full(len(i), sid), sold+t[0], net, early, hit,
                            np.column_stack(feat)[i-1]]).astype("f")


def build(seed, blocks, market, volumes):
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    rows = []
    for (sid, raw), q in zip(blocks, volumes):
        g = own(s.shuffle(raw, market, signs, seed, sid), q, sid)
        if g is not None:
            rows.append(g)
    data = np.vstack(rows)
    del rows
    data = data[np.argsort(data[:, 0], kind="stable")]
    np.save(OUT/f"bars{seed}.npy", data)
    print("bars", seed, data.shape, flush=True)


def prepare():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    volumes = []
    for sid, raw in blocks:
        z = s.a.cut(np.load(s.b.ROOT/(NAMES[sid]+".npy"), mmap_mode="r"))
        i = np.searchsorted(z[:, 0], raw[0, 0]*4)
        z = z[i:i+4*len(raw)]
        volumes.append((z[:, 4]*z[:, 5]).reshape(-1, 4).sum(1))
    for seed in [1, 2, 3, 4, 5, 0]:
        build(seed, blocks, market, volumes)



def jan(year):
    return int(np.datetime64(str(year)+"-01-01", "h").astype(int)//4)


def floors(score):
    n = len(score)//6
    best = score.reshape(n, 6, -1).max(1)
    floor = np.full(n, np.inf)
    for day in range(90, n):
        v = np.partition(best[day-90:day].ravel(), -135)[-135]
        if np.isfinite(v):
            floor[day] = v
    return floor


def market_features(d):
    t = d[:, 0].astype(int)
    sid = d[:, 1].astype(int)
    a = d[:, 6:]
    med = pd.DataFrame(a[:, [4, 6]]).groupby(t).transform("median").values
    breadth = np.bincount(t, weights=a[:, 14] > 0)[t]/np.bincount(t)[t]
    btc = np.full((s.END, 3), np.nan, np.float32)
    btc[t[sid == BTC]] = a[sid == BTC][:, [4, 6, 8]]
    return np.column_stack([a, breadth.astype("f"), med, btc[t], a[:, [4, 6]]-med])


def training(d, cut):
    valid = (d[:, 2] < cut) & np.isfinite(d[:, 3]) & ((d[:, 0]-1) % 3 == 0)
    i = np.flatnonzero(valid)
    t = d[i, 0].astype(int)
    net = np.clip(d[i, 3]*100, -30, 30)
    return i, net-np.bincount(t, weights=net)[t]/np.bincount(t)[t]


def peers(d, index):
    row = d[index]
    left, right = np.searchsorted(d[:, 0], [row[0], row[0]+1])
    g = d[left:right]
    # Neighbors selected before checking outcomes.
    others = g[g[:, 1] != row[1]]
    near = others[np.argsort(abs(others[:, 15]-row[15]), kind="stable")[:10], 3]
    ref = np.nanmean(g[:, 3]) if np.isfinite(g[:, 3]).any() else np.nan
    return ref, near.mean() if len(near) == 10 else np.nan


def fit(seed):
    from catboost import CatBoostRegressor
    d = np.load(OUT/f"bars{seed}.npy", mmap_mode="r")
    t = d[:, 0].astype(int)
    sid = d[:, 1].astype(int)
    X = market_features(d)
    free = np.zeros(len(NAMES))
    rows = []
    for year in range(2020, 2024):
        start, end = jan(year), jan(year+1)
        ix, y = training(d, start-720)
        model = CatBoostRegressor(iterations=300, depth=4, learning_rate=.05, random_seed=42,
                                  thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(X[ix], y)
        a = start-540
        l, r = np.searchsorted(t, [a, end])
        pred = model.predict(X[l:r], thread_count=2)
        grid = np.full((end-a, len(NAMES)), -np.inf)
        grid[t[l:r]-a, sid[l:r]] = pred
        cut = floors(grid)
        if seed == 0:
            np.save(OUT/f"score{year}.npy", grid[540:].astype("f"))
        for i in l+np.flatnonzero(pred > cut[(t[l:r]-a)//6]):
            k = sid[i]
            if t[i] < free[k]:
                continue
            free[k] = d[i, 2] if np.isfinite(d[i, 3]) else s.END
            rows.append([year, t[i], NAMES[k], *d[i, 3:6], *peers(d, i)])
        print("fit", seed, year, len(ix), len(rows), flush=True)
    g = pd.DataFrame(rows, columns="year t sym net early hit market near".split())
    g["month"] = pd.to_datetime(g.t*4, unit="h").dt.strftime("%Y%m")
    g["excess"] = g.net-g.market
    g["matched"] = g.net-g.near
    g.to_csv(OUT/f"test{seed}.csv", index=False)


def run():
    import time
    for seed in [1, 2, 3, 4, 5, 0]:
        path = OUT/f"bars{seed}.npy"
        for _ in range(600):
            if path.exists():
                time.sleep(2)
                break
            time.sleep(2)
        fit(seed)



def interval(g, key):
    u = g.groupby("month")[key].agg(["sum", "count"]).values
    if not len(u) or not u[:, 1].sum():
        return np.nan, np.nan, np.nan
    sample = np.random.default_rng(27).multinomial(len(u), np.ones(len(u))/len(u), 20000) @ u
    a = sample[sample[:, 1] > 0]
    v = a[:, 0]/a[:, 1]
    return (*np.quantile(v*100, [.1, .9]), (v > 0).mean())


def report(watchlist, exchange):
    cols = ["net", "excess", "matched", "early", "hit"]
    results = []
    def line(label, g):
        print(label, len(g), g.net.count(), g.matched.count(), g.early.count(), g.hit.count(),
              (g[cols].mean()*100).round(4).to_list(), flush=True)
        results.append([label, len(g), g.sym.nunique(), *g[cols].count(), *(100*g[cols].mean())])
    noise = []
    for seed in range(1, 6):
        z = pd.read_csv(OUT/f"test{seed}.csv")
        line(seed, z)
        noise.append(z[cols].mean())
    g = pd.read_csv(OUT/"test0.csv")
    line("all", g)
    for year, a in g.groupby("year"):
        line(year, a)
    outside = ~g.sym.isin(json.loads(Path(watchlist).read_bytes()))
    info = json.loads(Path(exchange).read_bytes())
    status = {e["symbol"]: e["status"] for e in info["symbols"]}
    print("status snapshot", info.get("serverTime"))
    line("outside", g[outside])
    line("inside", g[~outside])
    line("absent", g[~g.sym.isin(status)])
    line("halted", g[g.sym.map(status).isin(["BREAK", "HALT"])])
    line("trading", g[g.sym.map(status) == "TRADING"])
    trimmed = g.dropna(subset=["net"]).sort_values("net").iloc[:-int(np.ceil(g.net.count()*.01))]
    line("trimmed", trimmed)
    passed = True
    for k in ["excess", "matched"]:
        ci = interval(g, k)
        wins = sum(g[k].mean() > n[k] for n in noise)
        years = (g.groupby("year")[k].mean() > 0).sum()
        print(k, ci, wins, years, "outside", interval(g[outside], k))
        passed &= ci[2] >= .8 and wins >= 4 and years >= 3 and trimmed[k].mean() > 0
    print("PASS" if passed else "FAIL")
    pd.DataFrame(results, columns=["sample", "signals", "symbols"]+
                 ["n_"+k for k in cols]+[k+"_pct" for k in cols]).to_csv(OUT/"broad.csv", index=False)
    return passed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("watchlist", type=Path)
    parser.add_argument("exchange", type=Path)
    args = parser.parse_args()
    prepare()
    run()
    report(args.watchlist, args.exchange)
