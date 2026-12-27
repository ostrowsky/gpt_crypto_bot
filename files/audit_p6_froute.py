"""See docs/specs/p6-froute.md. Offline only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_froute_crash as crash

p, s, OUT = crash.parent, crash.s, crash.OUT
MODELS = p.r.MODELS
RULES = ["special", "hierarchy", "transition", "gate", "defense", "combined"]


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    blocks, market = s.load(min_bars=1)
    origin = s.a.START//4
    shape = s.END-origin, len(s.a.NAMES)
    btc, = np.flatnonzero(s.a.NAMES == "BTCUSDT")
    eth, = np.flatnonzero(s.a.NAMES == "ETHUSDT")
    volume = np.full(shape, np.nan)
    for sid, name in enumerate(s.a.NAMES):
        z = s.a.cut(np.load(s.b.ROOT/(name+".npy"), mmap_mode="r"))
        if not len(z):
            continue
        for part in np.split(z, np.flatnonzero(np.diff(z[:, 0]) != 1)+1):
            part = part[int(-part[0, 0]) % 4:]
            part = part[:len(part)//4*4]
            ix = part[::4, 0].astype(int)//4-origin
            volume[ix, sid] = (part[:, 4]*part[:, 5]).reshape(-1, 4).sum(1)
    for seed in range(21):
        z = np.load(p.OUT/f"{seed}.npy")
        signs = np.random.default_rng(seed).choice([-1, 1], s.END)
        close = np.full(shape, np.nan)
        for sid, raw in blocks:
            bars = s.shuffle(raw, market, signs, seed, sid)
            close[bars[:, 0].astype(int)-origin, sid] = bars[:, 4]
        rows = []
        for t in z[:, 0].astype(int):
            j = t-origin
            prev = p.bits(close[j-187:j-6], volume[j-90:j-6], btc, eth)
            week = close[j-43:j, btc]
            rows.append([*prev[6:], float(week[-1] > week[0]) if np.isfinite(week).all() else np.nan])
        np.save(OUT/f"prev{seed}.npy", rows)
        print(seed, len(rows), flush=True)



def cluster_lower(y, months):
    _, idx = np.unique(months, return_inverse=True)
    if len(y) == 0 or idx.max() < 2:
        return -np.inf
    scores = np.bincount(idx, y-y.mean())
    return y.mean()-np.linalg.norm(scores)*np.sqrt(len(scores)/(len(scores)-1))/len(y)


def shrink(net, prior):
    return (net.sum(0)+20*prior)/(len(net)+20)


def pick(i, ts, sold, y, months, f, long, change, weekly):
    past = (sold < ts[i]) & np.isfinite(y).all(1)
    local = past & (f == f[i]).all(1)
    pool = y[past].mean(0) if past.sum() >= 20 else np.eye(len(MODELS))[MODELS.index("joint")]
    sample = local if local.sum() >= 20 else past
    base = y[local].mean(0) if local.sum() >= 20 else pool
    original = int(base.argmax())
    if past.sum() >= 20:
        scores = [shrink(y[local], pool), shrink(y[local & (long == long[i])], base),
                  shrink(y[local & (change == change[i])], base)]
    else:
        scores = [base]*3

    def guard(k):
        return k if k >= 0 and cluster_lower(y[sample, k], months[sample]) > 0 else -1

    def defense(k):
        if long[i] == 0 and np.isfinite(weekly[i]):
            return MODELS.index("first") if weekly[i] else -1
        return k

    result = [int(v.argmax()) for v in scores]
    result.extend([guard(original), defense(original), guard(defense(np.mean(scores, axis=0).argmax()))])
    return original, result


def evaluate(seed, g):
    z = np.load(p.OUT/f"{seed}.npy")
    prev = np.load(OUT/f"prev{seed}.npy")
    f = z[:, -2:]
    change = np.where(np.isfinite(f+prev[:, :2]).all(1), (f != prev[:, :2]).any(1), np.nan)
    sales = pd.read_csv(p.r.x.OUT/f"{seed}.csv").groupby("t").sale.max()
    base = g[g.metric == "net"]
    ts = base.t.to_numpy()
    np.testing.assert_equal(ts, z[:, 0])
    np.testing.assert_equal(ts, sales.index.to_numpy())
    y = base[MODELS].to_numpy()
    args = ts, sales.to_numpy(), y, base.month.to_numpy(), f, z[:, 2], change, prev[:, 2]
    choices = [pick(i, *args) for i in range(len(ts))]
    np.testing.assert_equal([c[0] for c in choices], base.rotation_id.to_numpy())
    ids = pd.DataFrame([c[1] for c in choices], columns=RULES, index=ts)
    a = g.copy()
    a["state"] = pd.Series(2*f[:, 0]+f[:, 1], index=ts).loc[g.t].to_numpy()
    a["changed"] = pd.Series(change, index=ts).loc[g.t].to_numpy()
    values = g[MODELS].to_numpy()
    for key in RULES:
        selected = ids.loc[g.t, key].to_numpy()
        v = values[np.arange(len(g)), selected]
        a[key] = np.where((selected < 0) & np.isfinite(v), 0., v)
        a[key+"_id"] = selected
    return a


def report(data):
    actual = data[data.seed == 0]
    cols = MODELS+["rotation", "pooled"]+RULES
    print(actual.groupby("metric")[cols].mean().T.round(6))
    print(actual[actual.metric == "net"].groupby("state")[cols].mean().round(5).to_string())
    actual.groupby([actual.month//100, "metric"])[cols].agg(["mean", "count"]).to_csv(OUT/"annual.csv")
    tests, blocks, rows = [], [], []
    for metric in p.r.METRICS:
        g = data[(data.metric == metric) & data.rotation.notna()]
        a = g[g.seed == 0]
        for key in RULES:
            keep = a[key+"_id"] >= 0
            diff = a[key]-a.rotation
            rows.append([key, metric, len(a), keep.sum(), a[key].sum(), a[key][keep].mean(),
                         a.rotation[keep].mean(), a.rotation[~keep].sum()])
            if metric == "early":
                continue
            year = a.month//100
            null = (g[key]-g.rotation).groupby(g.seed).mean().loc[1:]
            assert len(null) == 20
            blocks.append(diff.groupby(a.month).sum())
            tests.append([metric, key, diff.mean(), diff[year != diff.groupby(year).sum().idxmax()].mean(),
                          diff.sort_values().iloc[:-5].mean(), (null < diff.mean()-1e-12).sum()])
    matched = pd.DataFrame(rows, columns="rule metric n kept total sent matched omitted".split())
    result = pd.DataFrame(tests, columns="metric rule lift noYear no5 wins".split())
    result["p"] = p.r.x.cr.q.adjusted(pd.concat(blocks, axis=1).fillna(0).to_numpy())
    result.to_csv(OUT/"checks.csv", index=False)
    matched.to_csv(OUT/"matched.csv", index=False)
    print(matched.round(6).to_string(index=False))
    print(result.round(6).to_string(index=False))
    print(actual[actual.metric == "net"].groupby("state").rotation.count())


def parallel(data, baskets):
    """Post-hoc equal event accounting; no implied synchronized intraday P&L."""
    rows = []
    for seed, g in data[data.metric == "net"].groupby("seed"):
        a = g.dropna(subset=["rotation"])
        b = baskets.loc[baskets.seed == seed, "net"]
        if b.empty:
            raise ValueError("missing basket sample")
        for rule in ["rotation", "defense", "combined"]:
            n = (a[rule+"_id"] >= 0).sum()
            total = a[rule].sum()+b.sum()
            rows.append([seed, rule, n, len(b), total/(len(a)+len(b)), total/(n+len(b))])
    result = pd.DataFrame(rows, columns="seed rule trend crash opportunity emitted".split())
    return result


def summary():
    g = pd.read_csv(OUT/"events.csv")
    b = pd.read_csv(OUT/"crash.csv")
    mix = parallel(g, b)
    mix.to_csv(OUT/"parallel.csv", index=False)
    print(mix[mix.seed == 0])
    print(b[b.seed == 0].groupby(b.month//100).net.agg(["count", "mean"]))
    a = g[(g.seed == 0) & (g.metric == "net")]
    print(a.groupby(a.month//100)[["rotation", "hierarchy", "transition", "combined"]].mean())
    print(a[["rotation", "hierarchy", "transition"]].median())
    print((a[["rotation", "hierarchy", "transition"]] > 0).sum())
    print((a[[k+"_id" for k in RULES]] >= 0).sum())


def run():
    parent = pd.read_csv(p.OUT/"choices.csv")
    data = pd.concat([evaluate(i, parent[parent.seed == i]) for i in range(21)], ignore_index=True)
    data.to_csv(OUT/"events.csv", index=False)
    report(data)


if __name__ == "__main__":
    prepare()
    run()
    if (OUT/"crash.csv").exists():
        summary()
