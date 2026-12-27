"""Offline only. See docs/specs/p6-faudit.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_froute as f
import audit_p6_crashbridge as bridge

s = f.s
OUT = f.OUT/"audit"
LEFT = int(np.datetime64("2019", "h").astype(int))//4


def permission(btc, eth, t):
    # Parent F defense: refuse only on weak majors and nonpositive BTC week.
    for pair in (btc, eth):
        assert len(pair) == s.END
    ok = np.isfinite(btc) & np.isfinite(eth)
    valid = np.r_[0, np.cumsum(ok)]
    majors = np.log(btc)+np.log(eth)
    trend = majors[t-1] > majors[t-181]
    week = btc[t-1] > btc[t-43]
    return (valid[t]-valid[t-181] != 181) | trend | week


def prepare():
    OUT.mkdir(exist_ok=True)
    blocks, _ = s.load(min_bars=1)
    close = {name: np.full(s.END, np.nan) for name in ["BTCUSDT", "ETHUSDT"]}
    d = pd.read_csv(f.p.r.x.OUT/"0.csv")
    groups = {k: set(g.sid) for k, g in d.groupby("t") if g.net.notna().all()}
    times = np.array(sorted(groups))
    peers = {t: [] for t in times}
    missing = {t: 0 for t in times}
    for sid, bars in blocks:
        t, o, high, low, c = bars.T
        name = s.a.NAMES[sid]
        if name in close:
            close[name][t.astype(int)] = c
        start = int(t[0])
        active = times[(times > start) & (times <= t[-1])]
        if not len(active) or len(c) < 367:
            continue
        sd, atr, _, _ = s.b.live.features(t, high, low, c)
        for stamp in active:
            i = stamp-start
            if sid in groups[stamp] or not np.isfinite(sd[i-1]):
                continue
            net = s.ordinary((sid, start, o, c, sd, atr), i)
            if np.isfinite(net):
                peers[stamp].append(net)
            else:
                missing[stamp] += 1
    calendar = permission(close["BTCUSDT"], close["ETHUSDT"], np.arange(LEFT, s.END))
    np.save(OUT/"calendar.npy", calendar)
    rows = []
    for stamp, g in d[d.t.isin(times)].groupby("t"):
        a = peers[stamp]
        np.testing.assert_allclose(np.mean(a), g.ref.iloc[0], atol=1e-10)
        rows.append([stamp, np.mean(a+list(g.net)), len(a), missing[stamp]])
    pd.DataFrame(rows, columns=["t", "market", "other", "missing"]).to_csv(OUT/"market.csv", index=False)



def scores(g, model):
    base = s.scores(g)
    base["P6A"] = base["random"]
    base["C"] = base["joint"]+g.corrScore.rank(ascending=False)
    return -base[model]


def bootstrap(g, key):
    a = g.dropna(subset=[key]).groupby("month")[key].agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(441).integers(len(a), size=(20000, len(a)))
    means = a[idx, 0].sum(1)/a[idx, 1].sum(1)
    print(key, g[key].count(), g[key].mean(), np.quantile(means, [.1, .9]), (means > 0).sum())


def nulls(events):
    rows = []
    for seed in range(1, 21):
        d = pd.read_csv(f.p.r.x.OUT/f"{seed}.csv")
        g = events[events.seed == seed].set_index("t").dropna(subset=["rotation"])
        ref = d.groupby("t").ref.first().reindex(g.index)
        rows.append([seed, len(g), g.rotation.mean(), (g.rotation-g.P6A).mean(),
                     (g.rotation-ref).mean()])
    a = pd.DataFrame(rows, columns="seed n net delta vsOther".split())
    a.to_csv(OUT/"null.csv", index=False)
    print("null", a.iloc[:, 1:].agg(["mean", "median", "min", "max"]))
    print("positive", (a.iloc[:, 2:] > 0).sum())
    print("null mean 80% resampling seeds",
          np.quantile(np.random.default_rng(56).choice(a.net.to_numpy(), (20000, 20)).mean(1), [.1, .9]))


def ranks(events):
    d = pd.read_csv(f.p.r.x.OUT/"0.csv")
    a = events[events.seed == 0].set_index("t").dropna(subset=["rotation"]).copy()
    rng = np.random.default_rng(91)
    random = np.zeros(20000)
    rows = []
    for t, g in d[d.t.isin(a.index)].groupby("t"):
        vals = g.net.to_numpy()
        model = f.MODELS[int(a.at[t, "rotation_id"])]
        pref = scores(g, model)
        np.testing.assert_allclose(s.weights(-pref.to_numpy()) @ vals, a.at[t, "rotation"], atol=1e-10)
        rho = pref.rank().corr(g.net.rank()) if pref.nunique() > 1 and g.net.nunique() > 1 else np.nan
        j = rng.integers(len(vals), size=len(random))
        k = rng.integers(len(vals)-1, size=len(random))
        random += (vals[j]+vals[k+(k >= j)])/2
        rows.append([t, model, len(g), rho, g.ref.iloc[0]])
    print("random pairs below F", (random < a.rotation.sum()).sum())
    b = pd.DataFrame(rows, columns="t model count rho otherMean".split()).set_index("t")
    a = a.join(b).join(pd.read_csv(OUT/"market.csv").set_index("t"))
    a["delta"] = a.rotation-a.P6A
    a["excess"] = a.rotation-a.market
    a["vsOther"] = a.rotation-a.otherMean
    a["year"] = a.month//100
    a["permit"] = a.defense_id >= 0
    print("counts", a[["count", "other", "missing"]].sum())
    print("mean", a[["rotation", "P6A", "market", "otherMean"]].mean())
    print("rho incl ties", a.rho.fillna(0).mean())
    for key in ["delta", "excess", "vsOther", "rho"]:
        bootstrap(a, key)
    print("omit top 5", a.delta.sort_values().iloc[:-5].mean())
    print(a.groupby("model").rho.agg(["size", "count", "mean"]))
    print("adaptive gate", a.groupby(a.gate_id >= 0).rotation.agg(["count", "mean"]))
    return a


def gap(y, mask):
    return y[mask].mean()-y[~mask].mean()


def within(y, mask, year):
    z = mask.astype(float)
    r = z-z.groupby(year).transform("mean")
    return (r*y).sum()/(r*r).sum()


def rotate_by_year(mask, years, rng):
    """Sensitivity only. Rotate labels in event order, not calendar days."""
    result = mask.copy()
    for year in np.unique(years):
        ix = years == year
        result[ix] = np.roll(mask[ix], rng.integers(ix.sum()))
    return result


def timing(a):
    calendar = np.load(OUT/"calendar.npy")
    ix = a.index.to_numpy()-LEFT
    assert ix.min() >= 0
    np.testing.assert_equal(calendar[ix], a.permit)
    offsets = np.random.default_rng(88).choice(np.arange(60, len(calendar)//6-59),
                                              size=1000, replace=False)
    masks = calendar[(ix[None, :]-6*offsets[:, None]) % len(calendar)]
    print("shift coverage", masks.sum(1).min(), masks.sum(1).max())
    rng = np.random.default_rng(67)
    rotations = [rotate_by_year(a.permit.to_numpy(), a.year.to_numpy(), rng) for _ in range(1000)]
    for key in ["rotation", "excess"]:
        y, m = a[key], a.permit
        shifts = np.array([gap(y, mask) for mask in masks])
        print("year rotations", key, sum(gap(y, v) < gap(y, m) for v in rotations))
        print(key, gap(y, m), within(y, m, a.year), (shifts < gap(y, m)).sum(),
              np.quantile(shifts, [.1, .9]))
        for label, g in [("no2021", a[a.year != 2021]), ("no5", a.nsmallest(len(a)-5, key))]:
            print(label, gap(g[key], g.permit))
    print(a.groupby(["year", "permit"])[["rotation", "excess"]].agg(["count", "mean"]))
    print(a.groupby("permit")[["rotation", "excess", "market"]].agg(["count", "mean"]))


def report(root):
    events = pd.read_csv(f.OUT/"events.csv")
    net = events[events.metric == "net"]
    nulls(net)
    a = ranks(net)
    timing(a)
    buys = np.array([bridge.hours(r["at"]) for r in bridge.read(root)["list"]])
    ts = a.index.to_numpy()*240
    last = np.searchsorted(buys, ts, side="right")-1
    a["after"] = (last >= 0) & (ts-buys[last] < 14*1440)
    a["crash"] = last
    a.to_csv(OUT/"audit.csv")
    known = (ts < bridge.hours("2023-01-01")) | (ts >= bridge.hours("2023-03-15"))
    z = a[known]
    print(z.groupby("after")[["rotation", "excess"]].agg(["count", "mean"]))
    print(z.groupby(["year", "after"])[["rotation", "excess"]].agg(["count", "mean"]))
    print("crash frequencies", z[z.after].groupby("crash").size().to_list())
    print("clustered", z[z.after].groupby("crash")[["rotation", "excess"]].mean().agg(["count", "mean"]))
    for key in ["rotation", "excess"]:
        print("post", key, gap(z[key], z.after), within(z[key], z.after, z.year),
              gap(z[z.year != 2021][key], z[z.year != 2021].after))
        trimmed = z.nsmallest(len(z)-5, key)
        print("no5", gap(trimmed[key], trimmed.after))
    for key in ["early", "hit"]:
        g = events[(events.seed == 0) & (events.metric == key)]
        print(key, g.groupby(g.defense_id >= 0).rotation.agg(["count", "sum", "mean"]))


if __name__ == "__main__":
    prepare()
    report(sys.argv[1])
