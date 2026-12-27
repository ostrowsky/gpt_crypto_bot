"""Offline only, docs/specs/p6-quality.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_sync as s

OUT = s.OUT / "quality_all_market"
RULES = list("ABCDE")+["all"]


def features(bars, market, vol, i):
    t, o, _, _, c = bars[i-42:i].T
    assert len(t) == 42
    v = vol[i-6:i]
    excess = np.log(c/o)-market[t.astype(int)]
    return [(excess.reshape(7, 6).sum(1) > 0).mean(), excess.sum(),
            np.log(c[-18:]/np.maximum.accumulate(c[-18:])).min(),
            np.log(c.min()/c[-1]),
            v @ np.sign(c[-6:]-o[-6:])/v.sum() if v.sum() else 0.]


def volumes(blocks):
    result = []
    last = None
    for sid, bars in blocks:
        if sid != last:
            z = s.a.cut(np.load(s.b.ROOT/(s.a.NAMES[sid]+".npy"), mmap_mode="r"))
            last = sid
        j = np.searchsorted(z[:, 0], bars[0, 0]*4)
        chunk = z[j:j+4*len(bars)]
        assert np.array_equal(chunk[::4, 0], bars[:, 0]*4)
        result.append(chunk[:, 5].reshape(-1, 4).sum(1))
    return result


def rank(g):
    base = s.scores(g)["joint"].to_numpy()
    added = g[list("ABCDE")].rank(ascending=False).to_numpy()
    return dict(random=base*0, joint=base, all=base+added.sum(1),
                **{k: base+v for k, v in zip("ABCDE", added.T)})


def replay(seed, blocks, original, volume):
    raw = pd.read_csv(s.OUT/f"{seed}.csv")
    prev = pd.read_csv(s.OUT/f"events{seed}.csv")
    s.validate(raw, prev)
    d = raw[raw["mode"] == "solo"].copy()
    signs = np.random.default_rng(seed).choice([-1, 1], s.END)
    market = np.zeros(s.END)
    counts = market.copy()
    paths = []
    for sid, bars in blocks:
        path = s.shuffle(bars, original, signs, seed, sid)
        paths.append(path)
        ix = path[:, 0].astype(int)
        market[ix] += np.log(path[:, 4]/path[:, 1])
        counts[ix] += 1
    market /= np.maximum(counts, 1)
    table = {}
    for (sid, _), bars, v in zip(blocks, paths, volume):
        table.setdefault(sid, []).append((int(bars[0, 0]), bars, v))
    x = []
    for r in d.itertuples():
        start, bars, v = next(q for q in table[r.sid] if 0 <= r.t-q[0] < len(q[1]))
        i = r.t-start
        assert s.onset(bars[:, 4], i) == r.price
        if np.isfinite(r.net):
            assert abs(bars[r.sale-start, 1]/bars[i, 1]*s.b.FEE-1-r.net) < 1e-9
        x.append(features(bars, market, v, i))
    d[list("ABCDE")] = np.array(x)
    rows = []
    for t, g in d.groupby("t"):
        values = g[["net", "early", "hit"]].to_numpy()
        for name, score in rank(g).items():
            net, early, hit = s.weights(score) @ values
            rows.append((seed, t, name, net, early, hit, net-g.ref.iloc[0]))
    f = pd.DataFrame(rows, columns="seed t rule net early hit excess".split())
    f["month"] = pd.to_datetime(f.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    for key in ["random", "joint"]:
        old = prev[(prev["mode"] == "solo") & (prev.name == key)]
        cols = ["net", "early", "hit", "excess"]
        np.testing.assert_allclose(f[f.rule == key][cols], old[cols], atol=1e-10)
    f.to_csv(OUT/f"{seed}.csv", index=False)
    print(seed, f.t.nunique(), flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    # Include short-lived segments in the contemporaneous market return.
    blocks, market = s.load(min_bars=1)
    vol = volumes(blocks)
    for seed in range(21):
        replay(seed, blocks, market, vol)



def adjusted(x):
    """Month totals, shared Rademacher draws, self-normalized maxT."""
    scale = np.linalg.norm(x, axis=0)
    y = x / np.where(scale > 0, scale, 1)
    signs = np.random.default_rng(77).choice([-1, 1], (9999, len(x)))
    maximum = (signs @ y).max(axis=1)
    p = (1+(maximum[:, None] >= y.sum(0)-1e-12).sum(0))/10000
    return np.where(scale > 0, p, 1.)


def report():
    frames = []
    for seed in range(21):
        f = pd.read_csv(OUT/f"{seed}.csv")
        assert f.seed.eq(seed).all() and not f.duplicated(["t", "rule"]).any()
        assert f.groupby("t").size().eq(8).all()
        assert set(f.t) == set(pd.read_csv(s.OUT/f"{seed}.csv").t)
        frames.append(f)
    actual = frames[0]
    metrics = ["net", "early", "hit", "excess"]
    print(actual.groupby("rule")[metrics].mean().round(6))
    print(actual.groupby("rule")[metrics].count().iloc[0].to_dict())
    print(actual.groupby("rule")[["early", "hit"]].sum().round(5))
    print("Complete across endpoints")
    print(actual.dropna().groupby("rule")[metrics].mean().round(6))
    print("Median event return")
    print(actual.groupby("rule").net.median().round(6))
    annual = actual.groupby([actual.month//100, "rule"])[metrics].agg(["count", "mean"])
    annual.to_csv(OUT/"annual.csv")
    all_data = pd.concat(frames).pivot(index=["seed", "month", "t"],
                                       columns="rule", values=metrics)
    deltas, rows = {}, []
    for metric in ["net", "hit"]:
        diff = all_data[metric].sub(all_data[metric]["joint"], axis=0)
        for key in RULES:
            x = diff[key].loc[0].dropna()
            month = x.groupby(level="month").sum()
            deltas[metric, key] = month
            year = x.index.get_level_values("month")//100
            best = x.groupby(year).sum().idxmax()
            null = diff[key].groupby(level="seed").mean().loc[1:]
            rows.append([metric, key, x.mean(), x[year != best].mean(),
                         x.sort_values().iloc[:-5].mean(), (null < x.mean()).sum()])
    tests = pd.DataFrame(rows, columns="metric rule lift omitYear omitFive wins".split())
    tests["p"] = adjusted(pd.DataFrame(deltas).fillna(0).to_numpy())
    tests.to_csv(OUT/"tests.csv", index=False)
    print(tests.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
    report()
