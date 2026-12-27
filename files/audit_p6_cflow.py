"""Offline C study. See docs/specs/p6-cflow.md."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_p6_fcoin as c

s, x = c.s, c.x
OUT = c.OUT/"demand"
R = c.neutral


def dynamics(feed, raw, bars, entries):
    out = np.full((len(entries), 3), np.nan)
    if not len(feed):
        return out
    i = entries[:, None]-np.arange(12, 0, -1)
    stamp = raw[i, 0]*x.cr.STEP
    a = feed[np.minimum(np.searchsorted(feed[:, 0], stamp), len(feed)-1)]
    t, p, q, b = a.transpose(2, 0, 1)
    ok = (stamp == t) & (p > 0) & (q > 0) & (b >= 0) & (b <= q) & np.isfinite(a).all(2)
    flip = (raw[i, 4] < raw[i, 1]) != (bars[i, 4] < bars[i, 1])
    b = np.where(flip, q-b, b)
    for j, n in enumerate((1, 3, 6)):
        good = ok[:, -2*n:].all(1)
        def share(k):
            return b[good, k].sum(1)/q[good, k].sum(1)
        out[good, j] = share(slice(-n, None))-share(slice(-2*n, -n))
    return out


def interest(feed, t):
    out = np.full(len(t), np.nan)
    if len(feed):
        times = (t[:, None]-[7, 1])*x.cr.STEP
        a = feed[np.minimum(np.searchsorted(feed[:, 0], times), len(feed)-1)]
        y = a[:, :, 1]
        good = ((a[:, :, 0] == times) & (y > 0) & np.isfinite(y)).all(1)
        out[good] = np.log(y[good, 1]/y[good, 0])
    return out


def recovery(close):
    age = np.argmin(close[:, ::-1], axis=1)
    low = close.min(1)
    speed = np.log(close[:, -1]/low)/np.maximum(age, 1)
    high = np.where(np.arange(17, -1, -1) <= age[:, None], close, 0).max(1)
    return np.column_stack([speed, close[:, -1]/high])


def stage(base, demand, n):
    w = c.slot(base, 1) if n == 1 else s.weights(-base)
    mask = (base >= np.sort(base)[-min(4, len(base))]) & np.isfinite(demand)
    mass = w[mask].sum()
    if mass > 0:
        v = demand[mask]
        w[mask] = mass*(c.slot(v, 1) if n == 1 or len(v) == 1 else s.weights(-v))
    return w


def choose(features, flow, extra, model):
    scores, w = c.selectors(*features.T, flow, model)
    base = R(scores["C"])
    spot, perp = flow.T
    speed, hold, h4, h12, h24, oi = extra.T
    rec = [R(features[:, 2]), R(speed), R(hold)]
    dyn = [R(v) for v in (h4, h12, h24)]
    agree = np.minimum(np.minimum(2*spot-1, 2*perp-1), oi)
    path = base+np.mean(rec, axis=0)
    delta = np.mean(dyn, axis=0)
    vote = R(perp)+delta+R(agree)
    vote[~np.isfinite(extra).all(1) | ~np.isfinite(agree)] = np.nan
    result = {k: w[k] for k in ("uniform", "F", "C", "C1", "C2")}
    for k, v in zip(("depth", "speed", "hold", "h4", "h12", "h24",
                     "recovery", "changes", "agreement"),
                    [*rec, *dyn, path-base, delta, R(agree)]):
        result[k] = s.weights(-(base+v))
    result["stage"] = stage(base, perp, 2)
    result["joint"] = stage(path, vote, 1)
    return result


def build():
    OUT.mkdir(exist_ok=True)
    blocks, market = s.load()
    decisions = pd.read_csv(c.f.OUT/"events.csv")
    with np.load(x.cr.FLOW/"previous.npz") as a, np.load(x.cr.FLOW/"current.npz") as b:
        feeds = {i: [c.load_feed((a, b), k+"_"+s.a.NAMES[i]) for k in ("U", "O")]
                 for i in set(sid for sid, _ in blocks)}
    for seed in range(21):
        d = pd.read_csv(x.OUT/f"{seed}.csv")
        with np.load(c.OUT/f"{seed}.npz") as data:
            np.testing.assert_equal(data["ids"], d[["t", "sid"]].to_numpy())
            gain, flow = data["gain"], data["flow"]
        groups = d.groupby("sid").indices
        signs = np.random.default_rng(seed).choice([-1, 1], s.END)
        t = d.t.to_numpy()
        z = np.full((len(t), 6), np.nan)
        for sid, raw in blocks:
            if sid not in groups:
                continue
            j = groups[sid]
            j = j[(t[j] >= raw[0, 0]) & (t[j] <= raw[-1, 0])]
            if not len(j):
                continue
            i = t[j]-int(raw[0, 0])
            assert i.min() >= 18
            bars = s.shuffle(raw, market, signs, seed, sid)
            z[j, :2] = recovery(bars[i[:, None]-np.arange(18, 0, -1), 4])
            z[j, 2:5] = dynamics(feeds[sid][0], raw, bars, i)
            z[j, 5] = interest(feeds[sid][1], t[j])
        assert np.isfinite(z[:, :2]).all()
        covered = np.isfinite(z).all(1) & np.isfinite(flow).all(1)
        a = decisions[(decisions.seed == seed) & (decisions.metric == "net")].set_index("t")
        for n in (30, 60):
            d[f"large{n}"] = np.where(np.isfinite(gain), gain >= n/100, np.nan)
            d[f"full{n}"] = d[f"large{n}"]*d.hit
        y = d[c.METRICS].to_numpy()
        features = d[["lead", "price", "corrScore"]].to_numpy()
        rows = []
        for stamp, ix in d.groupby("t").indices.items():
            model = c.f.MODELS[int(a.at[stamp, "rotation_id"])]
            for part, j in enumerate((ix, ix[covered[ix]], ix[~covered[ix]])):
                if len(j) < 2:
                    continue
                w = choose(features[j], flow[j], z[j], model)
                for k, v in zip(w, np.array(list(w.values())) @ y[j]):
                    rows.append([seed, stamp, a.at[stamp, "state"], part, k, len(j), *v])
        g = pd.DataFrame(rows, columns=["seed", "t", "state", "part", "rule", "n", *c.METRICS])
        old = pd.read_csv(c.OUT/f"grade{seed}.csv")
        for k in ("F", "C", "C1", "C2", "uniform"):
            np.testing.assert_allclose(g[(g.part == 0) & (g.rule == k)][c.METRICS],
                                       old[~old.subset & (old.rule == k)][c.METRICS], atol=1e-10)
        g.to_csv(OUT/f"{seed}.csv", index=False)
        print(seed, len(t), np.isfinite(z).sum(0), covered.sum(), flush=True)



def report():
    data = pd.concat([pd.read_csv(OUT/f"{i}.csv") for i in range(21)])
    data["month"] = pd.to_datetime(data.t*4, unit="h").dt.strftime("%Y%m").astype(int)
    real = data[data.seed == 0]
    for part in (0, 1, 2):
        sub = data[data.part == part]
        n = sub[sub.rule == "C"].groupby("seed").n.sum()
        print("names", part, n[0], n[1:].min(), n[1:].max())
        for metric in ("net", "hit"):
            means = sub.groupby(["seed", "rule"])[metric].mean().unstack()*100
            lift = means.sub(means.C, axis=0)
            print(part, metric, "wins vs null relative C",
                  (lift.iloc[1:] < lift.iloc[0]-1e-10).sum().to_dict())
            if metric == "net" and part == 0:
                print("null range", means.iloc[1:][["C", "F", "uniform", "joint"]].agg(["min", "mean", "max"]))
    base = real[(real.part == 0) & (real.rule == "C")]
    print("dates", pd.to_datetime([base.t.min()*4, base.t.max()*4], unit="h"))
    summary = real.groupby(["part", "rule"])[c.METRICS].mean()*100
    print(summary.loc[0].round(3).to_string())
    for part in (1, 2):
        print(part, summary.loc[part].loc[["F", "C", "uniform", "stage", "joint", "agreement", "changes"],
                                          ["net", "early", "hit"]].round(3))
    print(real[real.rule == "C"].groupby("part").agg({"n": ["sum", "size"], "net": "count",
                                                       "early": "count", "hit": "count"}))
    a = real[real.part == 0]
    for by in (a.month//100, a.state):
        print((100*a.groupby([by, "rule"]).net.mean().unstack()[["C1", "C2", "stage", "joint"]]).round(2))
    market = pd.read_csv(c.audit.OUT/"market.csv").set_index("t").market
    print("market", market.reindex(a[a.rule == "F"].t).describe())
    rows, totals = [], []
    for metric in ("net", "hit"):
        g = data[data.part == 0].pivot(index=["seed", "month", "t"], columns="rule", values=metric)
        if metric == "net":
            u = g.loc[0].copy()
            u.index = u.index.get_level_values("t")
            print("market diff", (100*u.sub(market, axis=0).mean()).round(3))
            print("null mean", (100*g.loc[1:].groupby(level=0).mean().mean()).round(3))
        for k in g.columns.difference(["uniform", "F", "C", "C2"]):
            for ref in ["uniform", "C", "F"] + (["C2"] if k == "C1" else []):
                v = (g[k]-g[ref]).dropna()*100
                d = v.loc[0]
                months = d.groupby(level=0).agg(["sum", "count"])
                totals.append(months["sum"])
                draws = np.random.default_rng(129).multinomial(len(months), np.ones(len(months))/len(months), 20000)
                boot = (draws @ months["sum"].values)/(draws @ months["count"].values)
                year = d.index.get_level_values(0)//100
                worst = d[year != d.groupby(year).sum().idxmax()].mean()
                null = v.loc[1:].groupby(level=0).mean()
                rows.append([metric, k, ref, d.mean(), *np.quantile(boot, [.1, .9]), (boot > 0).mean(),
                             worst, d.sort_values().iloc[:-5].mean(), null.mean(), (null < d.mean()-1e-10).sum()])
    r = pd.DataFrame(rows, columns="metric rule ref lift lo hi prob omitYear omit5 null wins".split())
    r["p"] = x.cr.q.adjusted(pd.concat(totals, axis=1).fillna(0).to_numpy())
    r.to_csv(OUT/"contrast.csv", index=False)
    print(r[(r.ref == "C") | ((r.metric == "net") & (r.ref == "uniform"))].round(3).to_string(index=False))


if __name__ == "__main__":
    build()
    report()
